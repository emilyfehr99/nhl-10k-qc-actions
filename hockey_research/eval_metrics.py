"""Data-science metrics for the hockey tracking/homography pipeline (no ground truth required).

Per-clip metrics (see columns in `eval_clip`):
  map_fit_pct          % of player-frames with a valid homography H (frames with H / frames with players)
  median_ft            median per-frame foot-point jitter (ft) of same-track players, consecutive frames
                       (homography + tracker stability proxy)
  neutral_ft           same jitter restricted to neutral zone (|x| < 25 ft)
  h_drift_median_ft    median ft shift of image foot points between consecutive homographies
                       (homography temporal stability)
  skaters_found_pct    mean on-ice skaters+goalies found per frame / 12 (5 skaters + G per team)
  boxes_named_pct      % of boxes with team in {HOME,AWAY} and a player_id
  id_switches_per_min  player_id slots that change underlying track_id, per minute (HOTA/IDF1 proxy)
  id_consistency_pct   % of consecutive same-player_id frames that keep the same track_id (IDF1 proxy)
  puck_coverage_pct    % of frames with a clean puck detection
  puck_drop_pct        % of raw puck candidates removed by sanitize_puck_tracks
  events_per_min       emitted events per minute of clip
  refine_flags         count of QC refine flags (qc.py)
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import events as EV  # noqa: E402
import qc as QC  # noqa: E402
from rink import image_to_feet  # noqa: E402

ON_ICE_EXPECTED = 12.0


def _jitter(pl: pd.DataFrame) -> float:
    """Median ft step between consecutive frames (<=2 apart) of the same track."""
    d = pl.dropna(subset=["foot_x_ft", "foot_y_ft"]).sort_values(["track_id", "frame"])
    if not len(d):
        return float("nan")
    g = d.groupby("track_id")
    dx = g["foot_x_ft"].diff()
    dy = g["foot_y_ft"].diff()
    df = g["frame"].diff()
    ok = ((df >= 1) & (df <= 2)).to_numpy()
    step = np.hypot(dx.to_numpy(), dy.to_numpy())[ok]
    return float(np.nanmedian(step)) if len(step) else float("nan")


def _h_drift(npz_path: Path, pl: pd.DataFrame) -> tuple[float, float]:
    """Median ft shift of players' foot points when using H(k-1) vs H(k) on same pixel."""
    if not npz_path.exists():
        return float("nan"), float("nan")
    z = np.load(npz_path)
    Hs = {int(k.split("_")[1]): z[k] for k in z.files if k.startswith("H_")}
    if len(Hs) < 2:
        return float("nan"), float("nan")
    fr = sorted(Hs)
    diffs, diffs_neu = [], []
    pl_g = pl.dropna(subset=["foot_x_px", "foot_y_px"]).groupby("frame")
    for a, b in zip(fr[:-1], fr[1:]):
        if b - a > 2 or a not in pl_g.groups or b not in pl_g.groups:
            continue
        pts = pl_g.get_group(b)[["foot_x_px", "foot_y_px"]].to_numpy(dtype=float)[:12]
        if not len(pts):
            continue
        pa = image_to_feet(Hs[a], pts)
        pb = image_to_feet(Hs[b], pts)
        dd = np.hypot(*(pa - pb).T)
        diffs.extend(dd.tolist())
        diffs_neu.extend(dd[np.abs(pb[:, 0]) < 25].tolist())
    return (
        float(np.median(diffs)) if diffs else float("nan"),
        float(np.median(diffs_neu)) if diffs_neu else float("nan"),
    )


def eval_clip(cdir: Path, name: str) -> dict:
    pl = pd.read_csv(cdir / "players_tracked.csv")
    if "player_id" not in pl.columns:
        pl["player_id"] = np.nan
    raw_pk = pd.read_csv(cdir / "pucks.csv")
    pk = EV.sanitize_puck_tracks(raw_pk, pl)
    ev = EV.detect_events(pl, pk)
    flags = QC.qc_clip(pl, raw_pk, pk, ev, clip_id=name)

    n_frames_players = pl["frame"].nunique()
    dur_min = max(1e-6, (pl["t"].max() - pl["t"].min()) / 60.0)

    # Homography map fit (from homographies.npz, or foot_x_ft coverage if npz wasn't saved)
    h_frames = set()
    npz = cdir / "homographies.npz"
    if npz.exists():
        h_frames = {int(k.split("_")[1]) for k in np.load(npz).files if k.startswith("H_")}
        map_fit = pl["frame"].isin(h_frames).mean() * 100
    else:
        map_fit = pl["foot_x_ft"].notna().mean() * 100

    # Tracking / jitter
    pl_ok = pl.dropna(subset=["foot_x_ft", "foot_y_ft"]).copy()
    med_ft = _jitter(pl_ok)
    neu_ft = _jitter(pl_ok[pl_ok["foot_x_ft"].abs() < 25])
    h_med, h_neu = _h_drift(npz, pl)

    # Skaters found + broadcast FOV context (40-45 ft TV zoom rarely shows all 12 on-ice skaters)
    tracked = pl[pl["team"].isin(["HOME", "AWAY"])]
    per_frame = tracked.groupby("frame").size()
    skaters_found = float(np.minimum(per_frame, ON_ICE_EXPECTED).mean() / ON_ICE_EXPECTED * 100) if len(per_frame) else float("nan")
    vis_med = float(per_frame.median()) if len(per_frame) else 0.0
    fov_x_span = float(pl_ok.groupby("frame")["foot_x_ft"].apply(lambda s: s.max() - s.min()).median()) if len(pl_ok) else float("nan")

    # Boxes named
    named = (pl["team"].isin(["HOME", "AWAY"]) & pl["player_id"].notna()).mean() * 100

    # ID switches: separate TRUE mid-shot track breaks from broadcast camera-cut slot reassignments!
    named_rows = pl[pl["player_id"].notna()].sort_values(["player_id", "frame"])
    sw_total, sw_mid_shot, same_pairs, kept = 0, 0, 0, 0
    has_shot = "shot_idx" in named_rows.columns
    for _, g in named_rows.groupby("player_id"):
        tids = g["track_id"].to_numpy()
        shots = g["shot_idx"].to_numpy() if has_shot else np.zeros(len(tids))
        same_pairs += len(tids) - 1
        chg = np.where(tids[1:] != tids[:-1])[0]
        sw_total += len(chg)
        if has_shot:
            sw_mid_shot += int(sum(1 for c in chg if shots[c + 1] == shots[c]))
        else:
            sw_mid_shot += len(chg)
        kept += (len(tids) - 1) - len(chg)
    switches_pm = sw_mid_shot / dur_min
    slot_trans_pm = sw_total / dur_min
    id_cons = (kept / same_pairs * 100) if same_pairs else float("nan")
    track_frag = float(pl["track_id"].nunique() / max(1, pl["player_id"].nunique()))

    # Puck: separate missing-H NaN rows from true bad-detection drops (OOB / teleport / static)
    puck_cov = len(pk) / max(1, n_frames_players) * 100
    n_nan_h = int(raw_pk["x_ft"].isna().sum()) if len(raw_pk) and "x_ft" in raw_pk.columns else 0
    puck_nan_h_pct = n_nan_h / max(1, len(raw_pk)) * 100
    n_valid_raw = max(1, len(raw_pk) - n_nan_h)
    puck_bad_det_pct = max(0, (len(raw_pk) - n_nan_h) - len(pk)) / n_valid_raw * 100
    ev_pm = len(ev) / dur_min

    refine = sum(1 for f in flags if f["severity"] == "refine")
    return {
        "clip": name,
        "frames": n_frames_players,
        "map_fit_pct": round(map_fit, 1),
        "homographies_npz": npz.exists(),
        "median_ft": round(med_ft, 3),
        "neutral_ft": round(neu_ft, 3),
        "h_drift_median_ft": round(h_med, 3),
        "h_drift_neutral_ft": round(h_neu, 3),
        "skaters_found_pct": round(skaters_found, 1),
        "visible_skaters_med": round(vis_med, 1),
        "fov_x_span_ft": round(fov_x_span, 1),
        "boxes_named_pct": round(named, 1),
        "mid_shot_switches_per_min": round(switches_pm, 2),
        "all_slot_transitions_per_min": round(slot_trans_pm, 2),
        "track_frag_ratio": round(track_frag, 2),
        "id_consistency_pct": round(id_cons, 1),
        "puck_coverage_pct": round(puck_cov, 1),
        "puck_nan_H_pct": round(puck_nan_h_pct, 1),
        "puck_bad_det_pct": round(puck_bad_det_pct, 1),
        "events_per_min": round(ev_pm, 2),
        "refine_flags": refine,
        "flags": [f["check"] for f in flags if f["severity"] == "refine"],
    }
