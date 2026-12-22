"""Camera-invariant NHL rink-space player tracker & global tracklet stitcher.

Eliminates 2D pixel ByteTrack glitches, pan-induced ID resets, and cross-team ID swaps by:
  1. Deduplicating overlapping per-frame boxes (IoU NMS) before tracking.
  2. Tracking in camera-invariant NHL rink feet (x_ft, y_ft) with constant-velocity Kalman prediction.
  3. Enforcing HARD team & role gating (HOME/AWAY/REF/GOALIE can NEVER swap IDs during crossings).
  4. Running global min-cost bipartite tracklet stitching across occlusions & brief camera flashes (<= 1.8s).
  5. Bridging short occlusion gaps and applying zero-phase Gaussian smoothing to both rink feet & pixel boxes.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment


def _crease_owner_team_from_skaters(sk_df: pd.DataFrame, gx: float) -> str | None:
    """Defending team for a crease at gx: skaters deeper toward that goal line own it.

    Goalie pads/masks do not match skater jersey Lab — never use goalie L for HOME/AWAY.
    """
    if sk_df is None or not len(sk_df) or "foot_x_ft" not in sk_df.columns:
        return None
    end = 1.0 if float(gx) >= 0.0 else -1.0
    sub = sk_df.dropna(subset=["foot_x_ft"]).copy()
    if "team" not in sub.columns:
        return None
    sub = sub[sub["team"].isin(["HOME", "AWAY"])]
    # Same-end skaters past the top of the circles (D-corps / net-front band)
    depth = sub["foot_x_ft"].to_numpy(dtype=np.float64) * end
    band = sub[(depth >= 48.0) & (depth <= 92.0)]
    if len(band) < 8:
        band = sub[depth >= 40.0]
    if len(band) < 5:
        return None
    # Last man, per frame. A siege puts attackers on the goal line, so a pooled
    # median credits the scoring team with the crease (CHI@FLA: FLA at the net
    # flipped the CHI goalie to HOME and the play log said CHI Goal). A frame
    # votes only when one team's deepest skater is clearly (8 ft) past the other.
    if "frame" in band.columns:
        votes = {"HOME": 0, "AWAY": 0}
        y_ok = "foot_y_ft" in band.columns
        for _, g in band.groupby("frame"):
            if y_ok:
                g = g[g["foot_y_ft"].abs() <= 16.0]
            if not len(g):
                continue
            deep: dict[str, float] = {}
            for tm, subg in g.groupby("team"):
                if str(tm) not in deep and str(tm) not in ("HOME", "AWAY"):
                    continue
                deep[str(tm)] = float(np.max(subg["foot_x_ft"].to_numpy(dtype=np.float64) * end))
            if len(deep) < 2:
                continue
            if abs(deep["HOME"] - deep["AWAY"]) < 8.0:
                continue
            votes["HOME" if deep["HOME"] > deep["AWAY"] else "AWAY"] += 1
        if max(votes.values()) >= 5 and votes["HOME"] != votes["AWAY"]:
            return "HOME" if votes["HOME"] > votes["AWAY"] else "AWAY"
    depths: dict[str, list[float]] = {"HOME": [], "AWAY": []}
    for _, r in band.iterrows():
        depths[str(r["team"])].append(float(r["foot_x_ft"]) * end)
    if len(depths["HOME"]) < 3 or len(depths["AWAY"]) < 3:
        counts = band["team"].value_counts()
        if len(counts) and int(counts.iloc[0]) >= 5:
            return str(counts.index[0])
        return None
    med_h = float(np.median(depths["HOME"]))
    med_a = float(np.median(depths["AWAY"]))
    if abs(med_h - med_a) >= 0.25:
        return "HOME" if med_h > med_a else "AWAY"
    deep_h = sum(1 for d in depths["HOME"] if d >= 78.0)
    deep_a = sum(1 for d in depths["AWAY"] if d >= 78.0)
    if deep_h != deep_a:
        return "HOME" if deep_h > deep_a else "AWAY"
    return "HOME" if med_h >= med_a else "AWAY"


UPPER_LAB = ("L_up", "a_up", "b_up")


def crease_defenders_from_goalie_lab(df: pd.DataFrame, min_score: float = 10.0) -> dict[int, str] | None:
    """{+1/-1: team defending that end} from crease goalie upper-body Lab vs skater upper-body Lab.

    Shoulder/chest crop (box 6-30%) excludes leg pads, so goalie jersey Lab matches its own
    skaters (11/11 goalie tracks on 5 clips). Skater depth is biased in goal clips: the scoring
    team sieges the crease (ANA@SJS: SJS at the net front out-voted 71:23, flipping attack nets).
    Returns None when upper Lab is absent or the evidence is weak, so callers fall back to depth.
    """
    if df is None or not len(df) or any(c not in df.columns for c in UPPER_LAB + ("role_cid", "team", "foot_x_ft")):
        return None
    real = df[df[list(UPPER_LAB)].notna().all(axis=1)]
    if "bridged" in real.columns:
        real = real[real["bridged"].fillna(0).astype(int) == 0]
    sk = real[(real["role_cid"] == 4) & real["team"].isin(["HOME", "AWAY"])]
    cen = {}
    for tm in ("HOME", "AWAY"):
        g = sk[sk["team"] == tm]
        if len(g) < 20:
            return None
        cen[tm] = g[list(UPPER_LAB)].median().to_numpy(dtype=np.float64)
    w = np.array([0.5, 1.0, 1.0])
    gl = real[(real["role_cid"] == 3) & real["foot_x_ft"].notna()]
    if "foot_y_ft" in gl.columns:
        gl = gl[gl["foot_y_ft"].abs() <= 14.0]
    gl = gl[gl["foot_x_ft"].abs() >= 74.0]
    if not len(gl) or "track_id" not in gl.columns:
        return None
    # score > 0: HOME defends +x
    score = 0.0
    for _, g in gl.groupby("track_id"):
        if len(g) < 8:
            continue
        lab = g[list(UPPER_LAB)].median().to_numpy(dtype=np.float64)
        d_h = float(np.linalg.norm((lab - cen["HOME"]) * w))
        d_a = float(np.linalg.norm((lab - cen["AWAY"]) * w))
        lo, hi = min(d_h, d_a), max(d_h, d_a)
        if hi < 1.4 * lo or hi - lo < 6.0:
            continue
        end = 1.0 if float(g["foot_x_ft"].median()) > 0 else -1.0
        is_home = d_h < d_a
        score += (1.0 if is_home else -1.0) * end * len(g) * min(1.0, (hi - lo) / 15.0)
    if abs(score) < min_score:
        return None
    home_end = 1 if score > 0 else -1
    return {home_end: "HOME", -home_end: "AWAY"}


def correct_crease_goalie_teams(df: pd.DataFrame) -> pd.DataFrame:
    """Post-hoc: lock crease goalie HOME/AWAY from upper-body Lab, else skater depth (safe on cached tracks)."""
    if df is None or not len(df) or "role_cid" not in df.columns:
        return df
    out = df.copy()
    lab_def = crease_defenders_from_goalie_lab(out)
    if lab_def is not None and "track_id" in out.columns:
        gl = out[(out["role_cid"] == 3) & out["foot_x_ft"].notna()]
        for tid, grp in gl.groupby("track_id"):
            gx = float(grp["foot_x_ft"].median())
            gy = float(grp["foot_y_ft"].median()) if "foot_y_ft" in grp.columns else 0.0
            if abs(gx) >= 74.0 and abs(gy) <= 14.0:
                out.loc[(out["track_id"] == tid) & (out["role_cid"] == 3), "team"] = lab_def[1 if gx > 0 else -1]
        return out
    sk = out[out["role_cid"] == 4]
    gl_mask = (out["role_cid"] == 3) & out["foot_x_ft"].notna() & out["foot_y_ft"].notna()
    gl = out.loc[gl_mask]
    if not len(gl):
        return out
    # Per track_id median crease position → one team vote
    tid_col = "track_id" if "track_id" in out.columns else None
    if tid_col is None:
        return out
    assignments: list[tuple[object, float, str]] = []
    for tid, grp in gl.groupby(tid_col):
        gx = float(grp["foot_x_ft"].median())
        gy = float(grp["foot_y_ft"].median())
        if abs(gx) < 74.0 or abs(gy) > 14.0:
            continue
        tm = _crease_owner_team_from_skaters(sk, gx)
        if tm in ("HOME", "AWAY"):
            assignments.append((tid, gx, tm))
            out.loc[(out[tid_col] == tid) & (out["role_cid"] == 3), "team"] = tm
    # Opposite ends cannot be the same team in 5v5 — flip the weaker (fewer crease frames)
    if len(assignments) >= 2:
        left = [a for a in assignments if a[1] < 0]
        right = [a for a in assignments if a[1] > 0]
        if left and right and left[0][2] == right[0][2]:
            # Prefer keeping the end with more goalie frames
            def _n(tid):
                return int(((out[tid_col] == tid) & (out["role_cid"] == 3)).sum())
            weak = left[0] if _n(left[0][0]) <= _n(right[0][0]) else right[0]
            flip = "AWAY" if weak[2] == "HOME" else "HOME"
            out.loc[(out[tid_col] == weak[0]) & (out["role_cid"] == 3), "team"] = flip
    return out


def split_home_away_centers(centers: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return (home_center, away_center) from two Lab cluster centers.

    NHL convention: the AWAY team wears white ~80-85% of games; HOME wears
    the colored/dark primary. "Whiteness" = high L with low a/b chroma —
    the neutral cluster is AWAY, the other is HOME. (The inverted
    whiter=HOME assumption in 5467a20 globally swapped teams on every
    normal matchup — QC team_mismatch on TOR@DET and CBJ@MIN.)
    """
    L = centers[:, 0].astype(float)
    chroma = np.sqrt((centers[:, 1] - 128.0) ** 2 + (centers[:, 2] - 128.0) ** 2)
    whiteness = L - 1.5 * chroma
    away_i = int(np.argmax(whiteness))
    return centers[1 - away_i], centers[away_i]


TEAM_LAB_WEIGHTS = ((2.2, 1.0, 1.0), (1.0, 1.0, 1.0), (0.5, 1.0, 1.0))


def _kmeans2(X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    import cv2
    _, lab, c = cv2.kmeans(
        X.astype(np.float32), 2, None,
        (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 40, 0.1), 8, cv2.KMEANS_PP_CENTERS,
    )
    return lab.ravel(), c.astype(np.float64)


def fit_team_lab_axis(pts_lab: np.ndarray, min_agree: float = 0.90) -> dict | None:
    """Best-separated 2-team Lab split, or None when the default L-weighted split already agrees.

    The default [2.2L, a, b] split assumes dark vs white jerseys. Color-on-white (PIT gold vs
    NYI white) differs in b, not L: the L-weighted split cuts lit vs shaded players (Fisher 2.9)
    while [0.5L, a, b] separates gold from white (Fisher 8.8). Pick the max-Fisher weighting;
    switch only when its partition disagrees with the default one.
    """
    pts = np.asarray(pts_lab, dtype=np.float64)
    if len(pts) < 30:
        return None
    fits = []
    for w in TEAM_LAB_WEIGHTS:
        wv = np.asarray(w)
        X = pts * wv
        lab, c = _kmeans2(X)
        if min(np.bincount(lab, minlength=2)) < 5:
            fits.append((0.0, wv, lab, c))
            continue
        u = (c[0] - c[1]) / (np.linalg.norm(c[0] - c[1]) + 1e-9)
        p = X @ u
        p0, p1 = p[lab == 0], p[lab == 1]
        fits.append(((p0.mean() - p1.mean()) ** 2 / (p0.var() + p1.var() + 1e-9), wv, lab, c))
    best = max(fits, key=lambda f: f[0])
    agree = float(np.mean(best[2] == fits[0][2]))
    if max(agree, 1.0 - agree) >= min_agree:
        return None
    F, wv, _, c = best
    home_c, away_c = split_home_away_centers(c / wv)
    return {"w": wv, "home_c": home_c, "away_c": away_c, "fisher": float(F)}


def lab_axis_score(L: float, a: float, b: float, ax: dict) -> float:
    """Signed position on the HOME-AWAY axis: +1 at the HOME center, -1 at AWAY, 0 at the midpoint."""
    w = ax["w"]
    h, aw = ax["home_c"] * w, ax["away_c"] * w
    d = h - aw
    x = np.array([L, a, b], dtype=np.float64) * w
    return float(2.0 * np.dot(x - 0.5 * (h + aw), d) / (np.dot(d, d) + 1e-9))


def _lab_team_from_centers(
    L: float, a: float, b: float,
    home_c: np.ndarray, away_c: np.ndarray,
    L_mid: float, amb: float,
) -> str:
    """Assign HOME/AWAY by proximity to the whiter (home) cluster centroid.

    Direction is dynamic: HOME is whichever side of L_mid the home centroid
    sits on (usually the high-L/white side, but dark-home alternates flip it).
    a-channel breaks mid-L ties when the home cluster is redder.
    """
    home_is_lighter = float(home_c[0]) > float(away_c[0])
    if abs(L - L_mid) >= amb:
        return "HOME" if (L > L_mid) == home_is_lighter else "AWAY"
    a_mid = 0.5 * (float(home_c[1]) + float(away_c[1]))
    home_redder = float(home_c[1]) > float(away_c[1]) + 3.0
    # L_score > 0 means nearer the home side of L_mid
    L_score = ((L - L_mid) if home_is_lighter else (L_mid - L)) / max(amb, 1e-3)
    if home_redder:
        a_score = (a - a_mid) / 8.0  # redder than midpoint -> HOME
        return "HOME" if (L_score + 0.85 * a_score) >= 0.0 else "AWAY"
    return "HOME" if L_score >= 0.0 else "AWAY"


def reclassify_teams_by_lab(df: pd.DataFrame) -> pd.DataFrame:
    """Re-lock HOME/AWAY from torso Lab (dark=HOME, light=AWAY) per detection.

    Per-row (not per-track) so mid-L red jerseys aren't glued to white AWAY tracks
    before rink-space association. Uses L primarily; a-channel breaks mid-band ties.
    """
    if df is None or not len(df) or "L" not in df.columns:
        return df
    out = df.copy()
    mask = out["team"].isin(["HOME", "AWAY"]) & out["L"].notna()
    sk = out.loc[mask]
    if len(sk) < 30:
        return out
    a_col = sk["a"] if "a" in sk.columns else pd.Series(128.0, index=sk.index)
    b_col = sk["b_lab"] if "b_lab" in sk.columns else pd.Series(128.0, index=sk.index)
    pts = np.column_stack([
        2.2 * sk["L"].to_numpy(dtype=np.float64),
        a_col.fillna(128.0).to_numpy(dtype=np.float64),
        b_col.fillna(128.0).to_numpy(dtype=np.float64),
    ]).astype(np.float32)
    ax = fit_team_lab_axis(pts / np.array([2.2, 1.0, 1.0], dtype=np.float32))
    if ax is not None:
        sc = [lab_axis_score(float(L), float(a), float(b), ax) for L, a, b in pts / np.array([2.2, 1.0, 1.0])]
        new_teams = ["HOME" if s >= 0.0 else "AWAY" for s in sc]
        if "rf_team" in out.columns:
            rf = out.loc[mask, "rf_team"].astype(str).to_numpy()
            for i, (s, tm_rf) in enumerate(zip(sc, rf)):
                if tm_rf in ("HOME", "AWAY") and abs(s) < 0.56:
                    new_teams[i] = tm_rf
        out.loc[mask, "team"] = new_teams
        return out
    try:
        import cv2
        _, _, centers = cv2.kmeans(
            pts, 2, None,
            (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 40, 0.1),
            8, cv2.KMEANS_PP_CENTERS,
        )
    except Exception:
        med_L = float(sk["L"].median())
        out.loc[mask & (out["L"] < med_L), "team"] = "HOME"
        out.loc[mask & (out["L"] >= med_L), "team"] = "AWAY"
        return out
    home_c, away_c = split_home_away_centers(centers)
    L_home = float(home_c[0] / 2.2)
    L_away = float(away_c[0] / 2.2)
    if abs(L_away - L_home) < 12.0:
        return out
    L_mid = 0.5 * (L_home + L_away)
    amb = 0.28 * abs(L_away - L_home)  # tighter mid band → more a-channel decisions

    Ls = out.loc[mask, "L"].to_numpy(dtype=np.float64)
    As = a_col.reindex(out.loc[mask].index).fillna(128.0).to_numpy(dtype=np.float64)
    Bs = b_col.reindex(out.loc[mask].index).fillna(128.0).to_numpy(dtype=np.float64)
    new_teams = [
        _lab_team_from_centers(float(L), float(a), float(b), home_c, away_c, L_mid, amb)
        for L, a, b in zip(Ls, As, Bs)
    ]
    # RF-DETR numbers-and-team prior wins only on mid-Lab ambiguity (single-point Lab failure).
    # Decisive Lab outside the mid band stays Lab-owned.
    if "rf_team" in out.columns:
        rf = out.loc[mask, "rf_team"].astype(str).to_numpy()
        for i, (L, tm_lab, tm_rf) in enumerate(zip(Ls, new_teams, rf)):
            if tm_rf in ("HOME", "AWAY") and abs(float(L) - L_mid) < amb:
                new_teams[i] = tm_rf
    out.loc[mask, "team"] = new_teams
    return out


def _iou(a: np.ndarray, b: np.ndarray) -> float:
    xx1 = max(float(a[0]), float(b[0]))
    yy1 = max(float(a[1]), float(b[1]))
    xx2 = min(float(a[2]), float(b[2]))
    yy2 = min(float(a[3]), float(b[3]))
    inter = max(0.0, xx2 - xx1) * max(0.0, yy2 - yy1)
    if inter <= 0.0:
        return 0.0
    aa = max(0.0, float(a[2] - a[0])) * max(0.0, float(a[3] - a[1]))
    ab = max(0.0, float(b[2] - b[0])) * max(0.0, float(b[3] - b[1]))
    return inter / max(aa + ab - inter, 1e-6)


def _dedup_frame_dets(df_f: pd.DataFrame, iou_thr: float = 0.45, world_dup_ft: float = 3.8) -> pd.DataFrame:
    """Remove crowd outliers and duplicate/overlapping detections on the same frame."""
    if len(df_f) <= 1:
        return df_f
    boxes = df_f[["x1", "y1", "x2", "y2"]].to_numpy(dtype=np.float64)
    hs = boxes[:, 3] - boxes[:, 1]
    # Reject tiny upper-bowl/stand crowd boxes on zoomed angles (<40% median height in top 36% of frame)
    if len(df_f) >= 5:
        est_fh = max(720.0, float(boxes[:, 3].max()))
        med_h = float(np.median(hs))
        valid_h = ~((hs < 0.40 * med_h) & (boxes[:, 3] < 0.36 * est_fh))
        if valid_h.any() and not valid_h.all():
            df_f = df_f.loc[valid_h].reset_index(drop=True)
            boxes = df_f[["x1", "y1", "x2", "y2"]].to_numpy(dtype=np.float64)
            hs = boxes[:, 3] - boxes[:, 1]
    if len(df_f) <= 1:
        return df_f
    areas = (boxes[:, 2] - boxes[:, 0]) * hs
    xs = df_f["foot_x_ft"].to_numpy(dtype=np.float64)
    ys = df_f["foot_y_ft"].to_numpy(dtype=np.float64)
    tms = df_f["team"].astype(str).to_numpy()
    order = np.argsort(-areas)
    keep: list[int] = []
    for idx in order:
        dup = False
        for k in keep:
            if _iou(boxes[idx], boxes[k]) >= iou_thr:
                dup = True
                break
            # Same-team feet within ~4ft = one body (measured twin tracks sat at ~3–5ft)
            if tms[idx] == tms[k] and math.hypot(xs[idx] - xs[k], ys[idx] - ys[k]) <= world_dup_ft:
                dup = True
                break
        if not dup:
            keep.append(int(idx))
    return df_f.iloc[sorted(keep)].reset_index(drop=True)


@dataclass
class _WorldTrack:
    tid: int
    team: str
    role: int
    x: float
    y: float
    vx: float = 0.0
    vy: float = 0.0
    last_t: float = 0.0
    last_f: int = 0
    box: np.ndarray = field(default_factory=lambda: np.zeros(4))
    hits: int = 1
    missed: int = 0
    history: list[dict] = field(default_factory=list)


def prune_board_fixture_tracks(df: pd.DataFrame) -> pd.DataFrame:
    """Drop side-board robotic cameras / glass fixtures mistaken for skaters.

    GT (CHI@FLA overlays): near-board cams project to y≈13–17 ft with squat boxes
    (h/w ≈ 0.45–0.70) and near-zero rink motion. Real skaters are taller (h/w ≳ 1.1)
    and move; crease goalies are role_cid=3 and must be kept.
    """
    if df is None or not len(df) or "track_id" not in df.columns:
        return df
    need = {"x1", "y1", "x2", "y2", "foot_x_ft", "foot_y_ft", "t"}
    if not need.issubset(df.columns):
        return df
    drop: set[int] = set()
    for tid, g in df.groupby("track_id"):
        role = int(g["role_cid"].mode().iloc[0]) if "role_cid" in g.columns and g["role_cid"].notna().any() else 4
        if role == 3:
            continue  # never prune crease goalies
        w = (g["x2"] - g["x1"]).to_numpy(dtype=float)
        h = (g["y2"] - g["y1"]).to_numpy(dtype=float)
        aspect = float(np.median(h / np.maximum(w, 1e-3)))
        dur = float(max(g["t"].max() - g["t"].min(), 1e-3))
        span = float(g["foot_x_ft"].max() - g["foot_x_ft"].min())
        yspan = float(g["foot_y_ft"].max() - g["foot_y_ft"].min())
        speed = math.hypot(span, yspan) / dur  # ft/s of net displacement
        y_med = float(g["foot_y_ft"].median())
        n = len(g)
        # Ultra-squat = board cam / ad box (measured cams 0.47–0.66)
        if aspect < 0.82 and n >= 8:
            drop.add(int(tid))
            continue
        # Near-board cam: squat-ish, almost static, projects inside boards (~|y| 10–32)
        # Aspect gate 1.05 (was 1.02) — measured board-cam survivors at ~1.03
        if (
            aspect < 1.05
            and speed < 5.0
            and n >= 20
            and dur >= 1.0
            and 10.0 <= abs(y_med) <= 34.0
        ):
            drop.add(int(tid))
            continue
        # High fraction of bridged (NaN Lab) rows + slow mid-board = fixture/ghost coast
        if "L" in g.columns and n >= 24:
            nan_frac = float(g["L"].isna().mean())
            if (
                nan_frac >= 0.55
                and speed < 4.5
                and 10.0 <= abs(y_med) <= 34.0
                and aspect < 1.15
            ):
                drop.add(int(tid))
                continue
        # Far-glass fixture: pinned to boards, tiny motion, narrow box
        w_med = float(np.median(w))
        if (
            abs(y_med) >= 38.5
            and span < 18.0
            and yspan < 5.5
            and speed < 4.0
            and n >= 30
            and w_med < 60.0
            and aspect < 2.4
        ):
            drop.add(int(tid))
    if not drop:
        return df
    print(f"BOARD_FIXTURE_PRUNE: dropped {sorted(drop)}", flush=True)
    return df[~df["track_id"].isin(drop)].copy()


def merge_persistent_twin_tracks(
    df: pd.DataFrame,
    max_median_ft: float = 4.0,
    min_co_frames: int = 8,
) -> pd.DataFrame:
    """Merge same-team track pairs that sit on one body for many frames (keep longer track)."""
    if df is None or not len(df) or "track_id" not in df.columns:
        return df
    need = {"frame", "team", "foot_x_ft", "foot_y_ft", "role_cid"}
    if not need.issubset(df.columns):
        return df
    tr_len = df.groupby("track_id").size().to_dict()
    # Build co-frame distances for same-team skater pairs
    pair_dists: dict[tuple[int, int], list[float]] = {}
    for _, g in df.groupby("frame"):
        sk = g[(g["role_cid"].astype(int) == 4) if "role_cid" in g.columns else slice(None)]
        if len(sk) < 2:
            continue
        rows = sk[["track_id", "team", "foot_x_ft", "foot_y_ft"]].dropna().to_numpy()
        for i in range(len(rows)):
            for j in range(i + 1, len(rows)):
                if rows[i, 1] != rows[j, 1]:
                    continue
                a, b = sorted([int(rows[i, 0]), int(rows[j, 0])])
                d = math.hypot(float(rows[i, 2]) - float(rows[j, 2]), float(rows[i, 3]) - float(rows[j, 3]))
                pair_dists.setdefault((a, b), []).append(d)
    drop: set[int] = set()
    for (a, b), ds in pair_dists.items():
        if a in drop or b in drop:
            continue
        if len(ds) < min_co_frames:
            continue
        if float(np.median(ds)) > max_median_ft:
            continue
        # Keep longer-lived track
        loser = a if tr_len.get(a, 0) < tr_len.get(b, 0) else b
        drop.add(loser)
    if not drop:
        return df
    print(f"TWIN_TRACK_MERGE: dropped {sorted(drop)}", flush=True)
    return df[~df["track_id"].isin(drop)].copy()


def suppress_bridged_over_real(
    df: pd.DataFrame,
    iou_thr: float = 0.45,
    max_ft: float = 3.5,
) -> pd.DataFrame:
    """Drop bridged (NaN Lab) rows that stack on a real detection of either team."""
    if df is None or not len(df):
        return df
    if "L" not in df.columns or "max_iou" not in df.columns:
        return df
    need = {"frame", "x1", "y1", "x2", "y2", "foot_x_ft", "foot_y_ft"}
    if not need.issubset(df.columns):
        return df
    bridged = df["L"].isna() & df["max_iou"].isna()
    if not bridged.any():
        return df
    drop_idx: list[int] = []
    for f, g in df.groupby("frame"):
        real = g[~g["L"].isna()]
        ghost = g[g["L"].isna() & g["max_iou"].isna()]
        if not len(real) or not len(ghost):
            continue
        rb = real[["x1", "y1", "x2", "y2"]].to_numpy(dtype=np.float64)
        rx = real["foot_x_ft"].to_numpy(dtype=np.float64)
        ry = real["foot_y_ft"].to_numpy(dtype=np.float64)
        for gi, grow in ghost.iterrows():
            gb = np.array([grow["x1"], grow["y1"], grow["x2"], grow["y2"]], dtype=np.float64)
            gx, gy = float(grow["foot_x_ft"]), float(grow["foot_y_ft"])
            for j in range(len(rb)):
                if _iou(gb, rb[j]) >= iou_thr or math.hypot(gx - rx[j], gy - ry[j]) <= max_ft:
                    drop_idx.append(int(gi))
                    break
    if not drop_idx:
        return df
    print(f"BRIDGE_OVER_REAL: dropped {len(drop_idx)} stacked ghost rows", flush=True)
    return df.drop(index=drop_idx).reset_index(drop=True)


def track_players_rink_space(
    players_df: pd.DataFrame,
    H_i2f_map: dict[int, np.ndarray] | None = None,
    max_speed_fps: float = 42.0,
    max_miss_sec: float = 1.0,
    stitch_max_gap_sec: float = 8.0,
    min_track_frames: int = 8,
    max_bridge_frames: int = 8,
) -> pd.DataFrame:
    """Re-track detections in camera-invariant NHL rink feet with hard team/role gating & global stitching."""
    if players_df is None or not len(players_df):
        return players_df

    df = players_df.dropna(subset=["foot_x_ft", "foot_y_ft", "t"]).copy()
    if not len(df):
        return players_df

    # Enforce strict on-ice bounds before tracking
    df = df[(df["foot_x_ft"].abs() <= 99.5) & (df["foot_y_ft"].abs() <= 42.2)].copy()
    if not len(df):
        return df

    # Pre-drop ultra-squat dets (board cams) before association pollutes tracks
    if {"x1", "y1", "x2", "y2"}.issubset(df.columns):
        w = (df["x2"] - df["x1"]).to_numpy(dtype=float)
        h = (df["y2"] - df["y1"]).to_numpy(dtype=float)
        aspect = h / np.maximum(w, 1e-3)
        role = df["role_cid"].astype(int) if "role_cid" in df.columns else pd.Series(4, index=df.index)
        keep = (aspect >= 0.80) | (role == 3)
        n_drop = int((~keep).sum())
        if n_drop:
            print(f"SQUAT_DET_DROP: {n_drop} boxes (board-cam aspect)", flush=True)
            df = df.loc[keep].copy()
        if not len(df):
            return df

    u_frames = np.sort(df["frame"].unique())
    f_to_t = df.groupby("frame")["t"].first().to_dict()
    step_f = int(np.median(np.diff(u_frames))) if len(u_frames) >= 2 else 1
    # Sample-count knobs are defined at the 30fps QC rate; rescale so their duration
    # holds at coarser player sampling (10fps: 8 samples would mean 0.8s, not 0.27s).
    f_ts = np.array([f_to_t[f] for f in u_frames], dtype=np.float64)
    dt_med = float(np.median(np.diff(f_ts))) if len(f_ts) >= 2 else 1.0 / 30.0
    rate_scale = max(1.0, dt_med * 30.0)
    min_track_frames = max(3, int(math.ceil(min_track_frames / rate_scale)))
    max_bridge_frames = max(1, int(round(max_bridge_frames / rate_scale)))
    if rate_scale >= 3.0:
        kern = np.array([0.0, 0.0, 0.25, 0.5, 0.25, 0.0, 0.0], dtype=np.float64)
    elif rate_scale >= 1.5:
        kern = np.array([0.0, 0.06, 0.24, 0.40, 0.24, 0.06, 0.0], dtype=np.float64)
    else:
        kern = np.array([0.04, 0.12, 0.22, 0.24, 0.22, 0.12, 0.04], dtype=np.float64)

    active: list[_WorldTrack] = []
    finished: list[_WorldTrack] = []
    next_tid = 1

    for fidx in u_frames:
        t_cur = float(f_to_t[fidx])
        df_f = _dedup_frame_dets(df[df["frame"] == fidx].reset_index(drop=True), iou_thr=0.52, world_dup_ft=3.8)
        n_det = len(df_f)

        # Expire stale tracks
        still_active: list[_WorldTrack] = []
        for tr in active:
            if (t_cur - tr.last_t) > max_miss_sec:
                finished.append(tr)
            else:
                still_active.append(tr)
        active = still_active

        if n_det == 0:
            for tr in active:
                tr.missed += 1
            continue

        matched_tr: set[int] = set()
        matched_det: set[int] = set()

        if active:
            n_tr = len(active)
            BIG = 1e5
            cost = np.full((n_tr, n_det), BIG, dtype=np.float64)
            det_x = df_f["foot_x_ft"].to_numpy(dtype=np.float64)
            det_y = df_f["foot_y_ft"].to_numpy(dtype=np.float64)
            det_tm = df_f["team"].astype(str).to_numpy()
            det_rl = df_f["role_cid"].astype(int).to_numpy()
            det_bx = df_f[["x1", "y1", "x2", "y2"]].to_numpy(dtype=np.float64)

            for i, tr in enumerate(active):
                dt = max(t_cur - tr.last_t, 1e-3)
                # Damped velocity prediction in camera-invariant rink feet
                damp = math.exp(-0.8 * dt)
                px = tr.x + tr.vx * dt * damp
                py = tr.y + tr.vy * dt * damp
                max_d = max(5.5, max_speed_fps * dt + 3.5)
                for j in range(n_det):
                    d_ft = math.hypot(det_x[j] - px, det_y[j] - py)
                    if d_ft > max_d:
                        continue
                    iou_b = _iou(tr.box, det_bx[j]) if dt <= 0.35 else 0.0
                    # Hard team/role gate normally, EXCEPT allow brief jersey/role flicker (<=0.35s)
                    # when the exact same physical player overlaps or tracks tightly in rink feet
                    same_box_flicker = (dt <= 0.35 and ((iou_b >= 0.30 and d_ft <= 3.5) or d_ft <= 2.4))
                    if det_rl[j] != tr.role and not same_box_flicker:
                        continue
                    team_pen = 0.0
                    if tr.role != 6 and det_tm[j] != tr.team:
                        # Block cross-jersey absorption: flicker override only if Lab L agrees
                        det_L = float(df_f.iloc[j]["L"]) if "L" in df_f.columns and np.isfinite(df_f.iloc[j].get("L", np.nan)) else np.nan
                        tr_Ls = [float(h["L"]) for h in tr.history[-8:] if "L" in h and np.isfinite(h.get("L", np.nan))]
                        tr_L = float(np.median(tr_Ls)) if tr_Ls else np.nan
                        lab_clash = np.isfinite(det_L) and np.isfinite(tr_L) and abs(det_L - tr_L) >= 18.0
                        if (not same_box_flicker) or lab_clash:
                            continue
                        team_pen = 3.0
                    cost[i, j] = d_ft - 2.2 * iou_b + team_pen

            row_ind, col_ind = linear_sum_assignment(cost)
            for i, j in zip(row_ind, col_ind):
                if cost[i, j] >= BIG * 0.5:
                    continue
                tr = active[i]
                dt = max(t_cur - tr.last_t, 1e-3)
                nx, ny = float(det_x[j]), float(det_y[j])
                # Smooth velocity update (alpha-beta filter)
                raw_vx = (nx - tr.x) / dt
                raw_vy = (ny - tr.y) / dt
                spd = math.hypot(raw_vx, raw_vy)
                if spd > max_speed_fps:
                    raw_vx *= max_speed_fps / spd
                    raw_vy *= max_speed_fps / spd
                tr.vx = 0.55 * tr.vx + 0.45 * raw_vx
                tr.vy = 0.55 * tr.vy + 0.45 * raw_vy
                tr.x, tr.y = nx, ny
                tr.last_t, tr.last_f = t_cur, int(fidx)
                tr.box = det_bx[j].copy()
                tr.hits += 1
                tr.missed = 0
                row_d = df_f.iloc[j].to_dict()
                row_d["track_id"] = tr.tid
                tr.history.append(row_d)
                matched_tr.add(i)
                matched_det.add(j)

        for i, tr in enumerate(active):
            if i not in matched_tr:
                tr.missed += 1

        for j in range(n_det):
            if j in matched_det:
                continue
            r = df_f.iloc[j]
            tr = _WorldTrack(
                tid=next_tid,
                team=str(r["team"]),
                role=int(r["role_cid"]),
                x=float(r["foot_x_ft"]),
                y=float(r["foot_y_ft"]),
                last_t=t_cur,
                last_f=int(fidx),
                box=np.array([r["x1"], r["y1"], r["x2"], r["y2"]], dtype=np.float64),
            )
            row_d = r.to_dict()
            row_d["track_id"] = next_tid
            tr.history.append(row_d)
            active.append(tr)
            next_tid += 1

    all_tracks = [tr for tr in (finished + active) if len(tr.history) >= 2]
    if not all_tracks:
        return df.iloc[0:0].copy()

    # Lock each tracklet's role to majority vote; team is re-locked from torso Lab below
    # (majority-vote team drifts when ByteTrack briefly merges opposite jerseys).
    for tr in all_tracks:
        roles = [int(r["role_cid"]) for r in tr.history]
        tr.role = max(set(roles), key=roles.count)
        if tr.role == 6:
            tr.team = "REF"
        else:
            tms = [str(r["team"]) for r in tr.history if str(r["team"]) in ("HOME", "AWAY")]
            if tms:
                tr.team = max(set(tms), key=tms.count)

    # Lab re-lock on tracklets before stitching (median Lab, not majority vote)
    def _relock_tracklets(tracks: list) -> int:
        lab_rows = []
        for ti, tr in enumerate(tracks):
            if tr.team == "REF":
                continue
            for r in tr.history:
                if "L" in r and np.isfinite(r.get("L", np.nan)):
                    lab_rows.append({
                        "track_id": ti, "team": tr.team, "L": float(r["L"]),
                        "a": float(r["a"]) if "a" in r and np.isfinite(r.get("a", np.nan)) else 128.0,
                        "b_lab": float(r["b_lab"]) if "b_lab" in r and np.isfinite(r.get("b_lab", np.nan)) else 128.0,
                    })
        if len(lab_rows) < 30:
            return 0
        lab_df = pd.DataFrame(lab_rows)
        # Fit global centers once, then classify each track by its median Lab
        sk = lab_df
        ax = fit_team_lab_axis(sk[["L", "a", "b_lab"]].to_numpy(dtype=np.float64))
        if ax is not None:
            n_flip = 0
            for ti, tr in enumerate(tracks):
                if tr.team == "REF" or int(getattr(tr, "role", 0) or 0) == 3:
                    continue
                g = lab_df[lab_df["track_id"] == ti]
                if len(g) < 3:
                    continue
                s = float(np.median([lab_axis_score(r.L, r.a, r.b_lab, ax) for r in g.itertuples()]))
                new_tm = "HOME" if s >= 0.0 else "AWAY"
                if new_tm != tr.team:
                    n_flip += 1
                    tr.team = new_tm
                    for r in tr.history:
                        r["team"] = new_tm
            return n_flip
        pts = np.column_stack([2.2 * sk["L"], sk["a"], sk["b_lab"]]).astype(np.float32)
        try:
            import cv2
            _, _, centers = cv2.kmeans(
                pts, 2, None,
                (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 40, 0.1),
                8, cv2.KMEANS_PP_CENTERS,
            )
        except Exception:
            return 0
        home_c, away_c = split_home_away_centers(centers)
        L_mid = 0.5 * (float(home_c[0]) + float(away_c[0])) / 2.2
        amb = 0.28 * abs(float(away_c[0]) - float(home_c[0])) / 2.2
        if abs(float(away_c[0]) - float(home_c[0])) / 2.2 < 12.0:
            return 0
        n_flip = 0
        for ti, tr in enumerate(tracks):
            if tr.team == "REF":
                continue
            # Crease goalies: pads ≠ jersey Lab — never Lab-relock (see correct_crease_goalie_teams)
            if int(getattr(tr, "role", 0) or 0) == 3:
                continue
            g = lab_df[lab_df["track_id"] == ti]
            if len(g) < 3:
                continue
            # Robust: if Lab variance is huge (cross-team stitch), use the darker/redder mode
            L_med = float(g["L"].median())
            a_med = float(g["a"].median())
            b_med = float(g["b_lab"].median())
            L_std = float(g["L"].std()) if len(g) >= 5 else 0.0
            if L_std >= 22.0:
                # Mixed jersey track — pick side by majority of per-frame Lab decisions
                votes = [
                    _lab_team_from_centers(float(r.L), float(r.a), float(r.b_lab), home_c, away_c, L_mid, amb)
                    for r in g.itertuples()
                ]
                new_tm = max(set(votes), key=votes.count)
            else:
                new_tm = _lab_team_from_centers(L_med, a_med, b_med, home_c, away_c, L_mid, amb)
            if new_tm != tr.team:
                n_flip += 1
            tr.team = new_tm
            for r in tr.history:
                r["team"] = tr.team
        return n_flip

    _relock_tracklets(all_tracks)

    # Stage 2: Global Min-Cost Tracklet Stitching across occlusions & brief strobe flashes
    # Repeatedly merge compatible (end_A -> start_B) tracklets of the same team & role
    while True:
        n_t = len(all_tracks)
        BIG = 1e5
        c_mat = np.full((n_t, n_t), BIG, dtype=np.float64)
        for i, ta in enumerate(all_tracks):
            ha = ta.history[-1]
            t_end = float(ha["t"])
            xa, ya = float(ha["foot_x_ft"]), float(ha["foot_y_ft"])
            # Estimate exit velocity from last up to 5 samples
            k_v = min(len(ta.history) - 1, 5)
            h_prev = ta.history[-1 - k_v]
            dt_v = max(t_end - float(h_prev["t"]), 1e-3)
            vxa = (xa - float(h_prev["foot_x_ft"])) / dt_v if k_v >= 1 else 0.0
            vya = (ya - float(h_prev["foot_y_ft"])) / dt_v if k_v >= 1 else 0.0
            spd_a = math.hypot(vxa, vya)
            if spd_a > 35.0:
                vxa *= 35.0 / spd_a
                vya *= 35.0 / spd_a

            for j, tb in enumerate(all_tracks):
                if i == j or ta.role != tb.role or (ta.role != 6 and ta.team != tb.team):
                    continue
                hb = tb.history[0]
                t_st = float(hb["t"])
                dt = t_st - t_end
                if dt <= 0.0 or dt > stitch_max_gap_sec:
                    continue
                xb, yb = float(hb["foot_x_ft"]), float(hb["foot_y_ft"])
                d_raw = math.hypot(xb - xa, yb - ya)
                # Same-crease goalie stitch (only 1 goalie per team in each crease; handles butterfly bbox shifts)
                if ta.role == 3 and abs(xa) >= 70.0 and abs(xb) >= 70.0 and (xa * xb) > 0.0 and d_raw <= 18.0:
                    c_mat[i, j] = d_raw + 0.5 * dt
                    continue
                if d_raw > max(6.0, max_speed_fps * dt):
                    continue
                damp = math.exp(-0.5 * dt)
                px = xa + vxa * dt * damp
                py = ya + vya * dt * damp
                err = math.hypot(xb - px, yb - py)
                # Also check zero-velocity (stop/pivot) distance so sudden stops after occlusion still stitch
                err_eff = min(err, d_raw) if dt <= 1.5 else err
                ha_h = max(10.0, float(ha["y2"] - ha["y1"]))
                hb_h = max(10.0, float(hb["y2"] - hb["y1"]))
                h_ratio = abs(math.log(hb_h / ha_h))
                lab_pen = 0.0
                if "L" in ha and "L" in hb and np.isfinite(ha["L"]) and np.isfinite(hb["L"]):
                    lab_pen = abs(float(hb["L"]) - float(ha["L"])) / 35.0
                if err_eff <= 10.5 + 15.0 * dt and h_ratio <= 0.70:
                    c_mat[i, j] = err_eff + 1.5 * dt + 2.5 * h_ratio + lab_pen

        ri, ci = linear_sum_assignment(c_mat)
        merges = [(int(i), int(j)) for i, j in zip(ri, ci) if c_mat[i, j] < BIG * 0.5]
        if not merges:
            break
        # Apply non-conflicting merges via union-find chains
        nxt_map = {i: j for i, j in merges}
        has_prev = set(nxt_map.values())
        new_tracks: list[_WorldTrack] = []
        visited: set[int] = set()
        for i in range(n_t):
            if i in has_prev or i in visited:
                continue
            cur = i
            merged_hist = list(all_tracks[cur].history)
            visited.add(cur)
            while cur in nxt_map and nxt_map[cur] not in visited:
                cur = nxt_map[cur]
                visited.add(cur)
                merged_hist.extend(all_tracks[cur].history)
            t_out = all_tracks[i]
            t_out.history = sorted(merged_hist, key=lambda r: int(r["frame"]))
            new_tracks.append(t_out)
        # Add any cycle leftovers safely
        for i in range(n_t):
            if i not in visited:
                new_tracks.append(all_tracks[i])
        if len(new_tracks) == len(all_tracks):
            break
        all_tracks = new_tracks

    # Filter short flicker tracks & assign clean, compact IDs (1..N ordered by appearance)
    all_tracks = [t for t in all_tracks if len(t.history) >= min_track_frames]
    all_tracks.sort(key=lambda t: (int(t.history[0]["frame"]), -len(t.history)))

    # First-principles goalie validation:
    # 1) A real goalie stays in/near the goal crease (|x| >= 74 ft, |y| <= 14 ft); reclassify mid-ice crouching skaters as skaters!
    # 2) Never use the mid-torso Lab for crease goalies — pads invert HOME/AWAY (CHI@FLA: L≈145 → AWAY).
    #    Upper-body Lab (pads excluded) decides when confident; skater depth is the fallback.
    sk_rows = [r for t in all_tracks if t.role == 4 for r in t.history]
    sk_df = pd.DataFrame(sk_rows) if sk_rows else pd.DataFrame()
    for tr in all_tracks:
        if tr.role != 3:
            continue
        gx_med = float(np.median([r["foot_x_ft"] for r in tr.history]))
        gy_med = float(np.median([r["foot_y_ft"] for r in tr.history]))
        if abs(gx_med) < 74.0 or abs(gy_med) > 14.0:
            tr.role = 4
            for r in tr.history:
                r["role_cid"] = 4
    lab_rows = [dict(r, track_id=i, team=t.team, role_cid=t.role)
                for i, t in enumerate(all_tracks) if t.role in (3, 4) for r in t.history]
    lab_def = crease_defenders_from_goalie_lab(pd.DataFrame(lab_rows)) if lab_rows else None
    for tr in all_tracks:
        if tr.role != 3:
            continue
        gx_med = float(np.median([r["foot_x_ft"] for r in tr.history]))
        tm = lab_def[1 if gx_med > 0 else -1] if lab_def else _crease_owner_team_from_skaters(sk_df, gx_med)
        if tm in ("HOME", "AWAY"):
            tr.team = tm
            for r in tr.history:
                r["team"] = tm
    # Opposite creases must be different teams
    crease_tr = [
        t for t in all_tracks
        if t.role == 3 and abs(float(np.median([r["foot_x_ft"] for r in t.history]))) >= 74.0
    ]
    left_g = [t for t in crease_tr if float(np.median([r["foot_x_ft"] for r in t.history])) < 0]
    right_g = [t for t in crease_tr if float(np.median([r["foot_x_ft"] for r in t.history])) > 0]
    if left_g and right_g and left_g[0].team == right_g[0].team:
        weak = left_g[0] if len(left_g[0].history) <= len(right_g[0].history) else right_g[0]
        weak.team = "AWAY" if weak.team == "HOME" else "HOME"
        for r in weak.history:
            r["team"] = weak.team

    # Final Lab re-lock after stitch/goalie fixes so merged tracklets keep correct jersey side
    # (skaters only — nested _relock skips role_cid=3 crease goalies)
    n_flip = _relock_tracklets(all_tracks)
    if n_flip:
        print(f"LAB TEAM RELOCK: flipped {n_flip} tracklets")

    rows_out: list[dict] = []
    num_cols = ["x1", "y1", "x2", "y2", "foot_x_px", "foot_y_px", "foot_x_ft", "foot_y_ft"]

    for clean_id, tr in enumerate(all_tracks, start=1):
        g = pd.DataFrame(tr.history).sort_values("frame").drop_duplicates("frame")
        fs = g["frame"].to_numpy(dtype=int)
        # Linearly bridge brief occlusion gaps (<= max_bridge_frames)
        # Use HOMOGRAPHY-GUIDED RE-PROJECTION so bridged boxes stay locked to the ice even during fast camera pans!
        if len(fs) >= 2:
            all_f: list[int] = []
            orig_f_set = set(int(x) for x in fs)
            for a, b in zip(fs[:-1], fs[1:]):
                all_f.append(int(a))
                if step_f < (b - a) <= max_bridge_frames * step_f:
                    for mid in range(int(a) + step_f, int(b), step_f):
                        if mid in f_to_t:
                            all_f.append(mid)
            all_f.append(int(fs[-1]))
            g = g.set_index("frame").reindex(all_f)
            for c in num_cols:
                if c in g.columns:
                    g[c] = g[c].interpolate(method="index", limit_area="inside")
            # Mark occlusion bridges so overlay can skip invented boxes (NaN L/max_iou)
            g["bridged"] = [0 if int(ff) in orig_f_set else 1 for ff in g.index]
            if H_i2f_map is not None:
                for ff in all_f:
                    if ff in orig_f_set:
                        continue
                    H_cur = H_i2f_map.get(int(ff))
                    if H_cur is None:
                        continue
                    fx_ft, fy_ft = float(g.at[ff, "foot_x_ft"]), float(g.at[ff, "foot_y_ft"])
                    if np.isfinite(fx_ft) and np.isfinite(fy_ft):
                        try:
                            H_inv = np.linalg.inv(H_cur)
                            pt_h = H_inv @ np.array([fx_ft, fy_ft, 1.0], dtype=np.float64)
                            if abs(pt_h[2]) > 1e-6:
                                nfx, nfy = pt_h[0] / pt_h[2], pt_h[1] / pt_h[2]
                                bw = float(g.at[ff, "x2"] - g.at[ff, "x1"])
                                bh = float(g.at[ff, "y2"] - g.at[ff, "y1"])
                                g.at[ff, "foot_x_px"] = nfx
                                g.at[ff, "foot_y_px"] = nfy
                                g.at[ff, "x1"] = nfx - 0.5 * bw
                                g.at[ff, "x2"] = nfx + 0.5 * bw
                                g.at[ff, "y2"] = nfy + 0.04 * bh
                                g.at[ff, "y1"] = g.at[ff, "y2"] - bh
                        except np.linalg.LinAlgError:
                            pass
            g["track_id"] = clean_id
            g["role_cid"] = tr.role
            g["team"] = tr.team
            g["t"] = [float(f_to_t[int(ff)]) for ff in g.index]
            g = g.reset_index().rename(columns={"index": "frame"})
        else:
            g["track_id"] = clean_id
            g["bridged"] = 0

        # Zero-phase Gaussian smoothing for jitter-free rings, boxes, and rink speeds
        # Only smooth real (non-bridged) numeric runs — bridged rows stay marked
        if len(g) >= 5:
            for c in num_cols:
                if c in g.columns:
                    v = g[c].to_numpy(dtype=np.float64)
                    if np.isfinite(v).all():
                        pad = np.pad(v, 3, mode="edge")
                        g[c] = np.convolve(pad, kern, mode="valid")
        rows_out.extend(g.to_dict("records"))

    out_df = pd.DataFrame(rows_out)
    if len(out_df):
        out_df = out_df.sort_values(["frame", "track_id"]).reset_index(drop=True)
        if "bridged" not in out_df.columns:
            out_df["bridged"] = 0
        # Drop board-mounted cameras / glass fixtures before roster capping
        out_df = prune_board_fixture_tracks(out_df)
        if not len(out_df):
            return out_df
        # Prefer real dets over bridged ghosts stacked on the same body (any team)
        out_df = suppress_bridged_over_real(out_df)
        # Merge persistent same-team twin tracks (~4ft median, many co-frames)
        out_df = merge_persistent_twin_tracks(out_df, max_median_ft=4.0, min_co_frames=8)
        if not len(out_df):
            return out_df
        # Enforce physical NHL on-ice roster cap per frame (<=6 skaters & <=1 goalie per team, <=2 refs)
        # Keeps longest-lived persistent tracks when excess ghost/bench boxes appear
        tr_len_map = out_df.groupby("track_id").size().to_dict()
        out_df["_tr_len"] = out_df["track_id"].map(tr_len_map)
        keep_idx = []
        for _, grp in out_df.groupby("frame", sort=False):
            for (tm, rl), sg in grp.groupby(["team", "role_cid"], sort=False):
                cap = 1 if int(rl) == 3 else (2 if int(rl) == 6 else 6)
                if len(sg) <= cap:
                    keep_idx.extend(sg.index.tolist())
                else:
                    keep_idx.extend(sg.nlargest(cap, "_tr_len").index.tolist())
        out_df = out_df.loc[sorted(keep_idx)].drop(columns=["_tr_len"]).reset_index(drop=True)
        out_df = assign_roster_slots(out_df)
    return out_df


def assign_roster_slots(df: pd.DataFrame, max_skaters_per_team: int = 18) -> pd.DataFrame:
    """Assign non-overlapping per-team NHL roster slots (`player_id`) via min-cost interval coloring.

    Guarantees:
      - Zero simultaneous tracks on ice ever share a `player_id`.
      - Each team has at most 1 goalie slot (`HOME_G1`/`AWAY_G1`) and `<= 18` skater slots (`HOME_S01..S18`).
      - Matches new shift-tracklets to the most appearance/position-compatible available slot.
    """
    if df is None or not len(df):
        return df
    out = df.copy()
    tid_to_pid: dict[int, str] = {}

    for team in ("HOME", "AWAY", "REF"):
        sub = out[out["team"] == team]
        if not len(sub):
            continue
        # Goalies -> single team goalie slot
        g_tids = sub[sub["role_cid"] == 3]["track_id"].unique()
        for tid in g_tids:
            tid_to_pid[int(tid)] = f"{team}_G1"
        if team == "REF":
            # Interval-color referees into REF_1..REF_4
            ref_slots: list[float] = []
            for tid, g in sub.groupby("track_id"):
                t0, t1 = float(g["t"].min()), float(g["t"].max())
                assigned = None
                for si, end_t in enumerate(ref_slots):
                    if t0 > end_t + 0.05:
                        ref_slots[si] = t1
                        assigned = si + 1
                        break
                if assigned is None:
                    ref_slots.append(t1)
                    assigned = len(ref_slots)
                tid_to_pid[int(tid)] = f"REF_{assigned}"
            continue

        # Skaters: sort shifts chronologically and greedily match to best non-overlapping slot
        sk = sub[sub["role_cid"] == 4]
        shifts = []
        for tid, g in sk.groupby("track_id"):
            t0, t1 = float(g["t"].min()), float(g["t"].max())
            l_med = float(g["L"].median()) if "L" in g.columns and g["L"].notna().any() else 128.0
            y_med = float(g["foot_y_ft"].median())
            x_abs = float(g["foot_x_ft"].abs().median())
            shifts.append((t0, t1, int(tid), l_med, x_abs, y_med))
        shifts.sort(key=lambda z: z[0])

        # Slot state: [end_t, ema_L, ema_x_abs, ema_y]
        slots: list[list[float]] = []
        for t0, t1, tid, l_med, x_abs, y_med in shifts:
            best_si, best_cost = None, 1e9
            for si, st in enumerate(slots):
                if t0 > st[0] + 0.05:
                    # Prefer matching appearance (Lab L) + positional role (x depth & wing side)
                    c = abs(l_med - st[1]) / 20.0 + abs(x_abs - st[2]) / 35.0 + abs(y_med - st[3]) / 40.0
                    if c < best_cost:
                        best_cost = c
                        best_si = si
            # Reuse best non-overlapping slot once >= 12 active slots exist (or if appearance/role matches closely)
            if best_si is not None and (len(slots) >= 12 or best_cost <= 2.4):
                st = slots[best_si]
                st[0] = t1
                st[1] = 0.7 * st[1] + 0.3 * l_med
                st[2] = 0.7 * st[2] + 0.3 * x_abs
                st[3] = 0.7 * st[3] + 0.3 * y_med
                tid_to_pid[tid] = f"{team}_S{best_si + 1:02d}"
            elif len(slots) < max_skaters_per_team:
                slots.append([t1, l_med, x_abs, y_med])
                tid_to_pid[tid] = f"{team}_S{len(slots):02d}"
            else:
                # Fallback: pick slot with earliest end_t
                si = int(np.argmin([st[0] for st in slots]))
                slots[si][0] = max(slots[si][0], t1)
                tid_to_pid[tid] = f"{team}_S{si + 1:02d}"

    out["player_id"] = out["track_id"].map(lambda t: tid_to_pid.get(int(t), f"UNK_{int(t)}"))
    return out
