"""Board-aware puck states on top of the existing track.

Direct detections stay direct. When the puck's last observed ice position is in a dasher shadow
(or the detector goes quiet while the puck is heading into one), this module:
  - keeps the last direct observation, velocity and timestamp
  - propagates several motion hypotheses (coast, board rebound, stopped by a nearby skater)
  - grows uncertainty with the unobserved interval
  - scores a later detection against those hypotheses

Predicted coordinates are written only as hypotheses. They are never marked observed.
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

import rink_visibility as RV

DIRECT = "DIRECTLY_OBSERVED"
PARTIAL = "PARTIALLY_OCCLUDED"
NEAR = "OCCLUDED_NEAR_BOARD"
FAR = "OCCLUDED_FAR_BOARD"
LOST = "TEMPORARILY_UNLOCALIZABLE"
REACQ = "REACQUIRED"

FRICTION = 1.8
BOARD_Y = 42.5
RESTITUTION = 0.55
MAX_GAP_S = 1.6


def _pose_map(H_map, frame_hw, poses: dict | None = None):
    out = {}
    for f, H in (H_map or {}).items():
        if poses and int(f) in poses and poses[int(f)] is not None:
            out[int(f)] = poses[int(f)]
            continue
        if H is None:
            continue
        out[int(f)] = RV.pose_for_frame(H, frame_hw)
    return out


def _coast_xy(last: dict, t: float) -> tuple[float, float, float, float]:
    """Coast with a side-board reflection. Returns x, y, vx, vy. Not an observation."""
    x = last["x"] + last["vx"] * t
    y = last["y"] + last["vy"] * t
    vx, vy = last["vx"], last["vy"]
    if abs(y) > BOARD_Y - 0.2 and abs(last["y"]) <= BOARD_Y:
        y = math.copysign(BOARD_Y - 0.3, y)
        vy = -RESTITUTION * vy
        # remaining time after the implied contact is ignored; position sits just inside the board
    x = float(np.clip(x, -99.0, 99.0))
    return x, y, vx, vy


def _gap_is_board_occlusion(pose, last: dict, dt: float) -> bool:
    """True only when the last sighting or the predicted in-ice position is fully hidden.

    Partial contact with the board lip is not enough: far boards often stay visible, and a
    detector gap there is a lost track rather than a hidden puck. Unknown pose cannot
    establish occlusion. A velocity estimated across a long hole between direct sightings
    is not used to invent a flight into the boards.
    """
    if pose is None or dt <= 0:
        return False
    last_vis = RV.classify_puck(pose, last["x"], last["y"])["visibility"]
    if last_vis == RV.FULL:
        return True
    if not last.get("vel_ok", True):
        return last_vis == RV.PARTIAL
    speed = math.hypot(last["vx"], last["vy"])
    steps = max(2, int(np.ceil(max(dt / 0.02, speed * dt / 0.25))))
    hidden_now = False
    for i in range(1, steps + 1):
        t = dt * i / steps
        x, y, _, _ = _coast_xy(last, t)
        if RV._signed_outside_rink(x, y) > 0.0:
            continue
        vis = RV.classify_puck(pose, x, y)["visibility"]
        if vis == RV.FULL:
            hidden_now = True
        elif i == steps:
            hidden_now = False if vis == RV.VISIBLE else hidden_now
    # Current predicted position must still be hidden. A puck that has already
    # returned to visible ice is a lost track, not an ongoing board occlusion.
    x, y, _, _ = _coast_xy(last, dt)
    if RV._signed_outside_rink(x, y) <= 0.0:
        vis_now = RV.classify_puck(pose, x, y)["visibility"]
        if vis_now == RV.VISIBLE:
            return False
        if vis_now == RV.FULL:
            return True
    return hidden_now or last_vis == RV.PARTIAL


def _hypotheses(x, y, vx, vy, dt, players_xy):
    """Plausible positions after dt seconds. Not observations."""
    hyps = []
    # Coast with ice friction.
    spd = math.hypot(vx, vy)
    if spd > 1e-3:
        dec = min(FRICTION * dt, spd)
        cvx, cvy = vx - dec * vx / spd, vy - dec * vy / spd
    else:
        cvx, cvy = vx, vy
    hyps.append({"kind": "coast", "x": x + cvx * dt, "y": y + cvy * dt, "vx": cvx, "vy": cvy})
    # Board rebound if the coast would cross a side board.
    yb = y + cvy * dt
    if abs(yb) > BOARD_Y - 0.2:
        hyps.append({
            "kind": "board_rebound",
            "x": x + cvx * dt,
            "y": math.copysign(BOARD_Y - 0.3, yb),
            "vx": cvx * 0.88,
            "vy": -RESTITUTION * cvy,
        })
    # A skater within reach can stop or redirect the puck; hold near the last observation.
    if players_xy:
        dmin = min(math.hypot(x - px, y - py) for px, py in players_xy)
        if dmin <= 6.0:
            hyps.append({"kind": "player_contact", "x": x, "y": y, "vx": 0.0, "vy": 0.0})
    return hyps


def annotate_board_track(
    pk: pd.DataFrame,
    H_map: dict,
    frame_hw: tuple[int, int],
    players: pd.DataFrame | None = None,
    fps: float = 60.0,
    poses: dict | None = None,
) -> tuple[pd.DataFrame, list[dict]]:
    """Add vis_state. Clear fabricated coordinates on unobserved frames inside a board occlusion."""
    if pk is None or not len(pk):
        return pk, []
    out = pk.copy()
    if "observed" not in out.columns:
        out["observed"] = True
    poses = _pose_map(H_map, frame_hw, poses)
    out["vis_state"] = DIRECT
    out["vis_class"] = RV.UNKNOWN
    hyps_log: list[dict] = []

    last = None  # last direct observation
    gap_open = False
    reacq_pending = False
    rows = out.sort_values("frame")
    for idx, r in rows.iterrows():
        f = int(r["frame"])
        t = float(r["t"]) if "t" in out.columns and np.isfinite(r.get("t", np.nan)) else f / max(fps, 1.0)
        observed = bool(r["observed"]) if not isinstance(r["observed"], str) else str(r["observed"]).lower() == "true"
        x, y = float(r.get("x_ft", np.nan)), float(r.get("y_ft", np.nan))
        pose = poses.get(f)
        vis = RV.classify_puck(pose, x, y) if np.isfinite(x) and np.isfinite(y) else {"visibility": RV.UNKNOWN, "near_side": None}
        out.at[idx, "vis_class"] = vis["visibility"]

        px, py = float(r.get("px", np.nan)), float(r.get("py", np.nan))
        if (not observed) and pose is not None and np.isfinite(px) and np.isfinite(py):
            if RV.first_surface(pose, (px, py))["surface"] == "dasher":
                # Belief landed on the opaque board. That pixel is not an ice observation.
                out.at[idx, "x_ft"] = np.nan
                out.at[idx, "y_ft"] = np.nan
                out.at[idx, "vis_class"] = RV.UNKNOWN
                x = y = float("nan")

        if observed and np.isfinite(x) and np.isfinite(y):
            if vis["visibility"] == RV.PARTIAL:
                state = PARTIAL
            elif gap_open or reacq_pending:
                state = REACQ
                # Compare the new detection with the open hypotheses.
                if hyps_log:
                    last_h = hyps_log[-1]["hypotheses"]
                    errs = [math.hypot(x - h["x"], y - h["y"]) for h in last_h]
                    hyps_log[-1]["reacquired"] = {"frame": f, "t": t, "best_err_ft": None if not errs else round(min(errs), 2)}
                gap_open = False
                reacq_pending = False
            else:
                state = DIRECT
            out.at[idx, "vis_state"] = state
            vx = vy = 0.0
            vel_ok = False
            if last is not None and t > last["t"]:
                dt_obs = t - last["t"]
                vx, vy = (x - last["x"]) / dt_obs, (y - last["y"]) / dt_obs
                # Velocity is usable only between nearby direct sightings.
                vel_ok = dt_obs <= 0.25 and math.hypot(vx, vy) <= 180.0
                if not vel_ok:
                    vx = vy = 0.0
            last = {"t": t, "frame": f, "x": x, "y": y, "vx": vx, "vy": vy, "vel_ok": vel_ok}
            continue

        # Unobserved. Decide whether the gap is a board occlusion.
        if last is None:
            out.at[idx, "vis_state"] = LOST
            continue
        dt = t - last["t"]
        if dt <= 0 or dt > MAX_GAP_S:
            out.at[idx, "vis_state"] = LOST
            gap_open = False
            continue
        pose_last = poses.get(last["frame"])
        last_vis = RV.classify_puck(pose_last, last["x"], last["y"])
        occluded = _gap_is_board_occlusion(pose_last, last, dt)
        if not occluded:
            # Ordinary detector gap. Keep the belief coordinate; it is not a board occlusion.
            out.at[idx, "vis_state"] = LOST
            continue
        near = bool(last_vis.get("near_side")) if last_vis.get("near_side") is not None else abs(last["y"]) >= 30
        out.at[idx, "vis_state"] = NEAR if near else FAR
        out.at[idx, "vis_class"] = RV.FULL
        # Do not present the belief coordinate as a located puck.
        out.at[idx, "x_ft"] = np.nan
        out.at[idx, "y_ft"] = np.nan
        out.at[idx, "observed"] = False
        gap_open = True
        reacq_pending = True
        pxy = []
        if players is not None and len(players) and "foot_x_ft" in players.columns:
            sub = players[players["frame"] == f][["foot_x_ft", "foot_y_ft"]].dropna()
            pxy = list(sub.itertuples(index=False, name=None))
        hyps = _hypotheses(last["x"], last["y"], last["vx"], last["vy"], dt, pxy)
        sigma = 1.5 + 6.0 * dt
        hyps_log.append({
            "frame": f, "t": round(t, 3), "state": out.at[idx, "vis_state"],
            "last_obs": {k: last[k] for k in ("frame", "t", "x", "y", "vx", "vy")},
            "sigma_ft": round(sigma, 2),
            "hypotheses": [{k: (round(v, 2) if isinstance(v, float) else v) for k, v in h.items()} for h in hyps],
        })
    return out, hyps_log


def reject_dasher_pixels(cands: list[dict], pose, px_key="px", py_key="py") -> list[dict]:
    """Drop detections whose pixel ray hits the opaque dasher before the ice. Ice detections stay."""
    if pose is None:
        return cands
    keep = []
    for c in cands:
        hit = RV.first_surface(pose, (float(c[px_key]), float(c[py_key])))
        if hit["surface"] == "dasher":
            continue
        keep.append(c)
    return keep
