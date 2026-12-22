#!/usr/bin/env python3
"""Deterministic goalie features from tracked rink coordinates.

Computes what is measurable — crease depth, lateral position vs shot,
screens in front, post-to-post movement, skating volume — so the LLM layer
only has to interpret, never measure. Per-team, per-segment; merged across
segments by game_intel.py.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

NET_X = 89.0


def _goalie_tracks(players_df: pd.DataFrame) -> dict[str, list[pd.DataFrame]]:
    """team -> list of per-track goalie position series (sorted by t)."""
    out: dict[str, list[pd.DataFrame]] = {}
    if players_df is None or not len(players_df):
        return out
    need = {"role_cid", "team", "track_id", "foot_x_ft", "foot_y_ft", "t"}
    if not need.issubset(players_df.columns):
        return out
    gl = players_df[players_df["role_cid"] == 3].dropna(subset=["foot_x_ft", "foot_y_ft", "t"])
    for (tm, tid), g in gl.groupby(["team", "track_id"]):
        if tm not in ("HOME", "AWAY"):
            continue
        g = g.sort_values("t")
        if len(g) >= 30:  # ~0.5s of tracking minimum
            out.setdefault(tm, []).append(g)
    return out


def _pos_at(track: pd.DataFrame, t: float) -> tuple[float, float] | None:
    """Nearest-in-time goalie position (tracks are ~60Hz; nearest row is <17ms off)."""
    if not len(track):
        return None
    i = int(np.argmin(np.abs(track["t"].to_numpy(dtype=float) - t)))
    row = track.iloc[i]
    return float(row["foot_x_ft"]), float(row["foot_y_ft"])


def _skater_dist_to_segment(px, py, x0, y0, x1, y1) -> float:
    dx, dy = x1 - x0, y1 - y0
    l2 = dx * dx + dy * dy
    if l2 < 1e-6:
        return math.hypot(px - x0, py - y0)
    u = max(0.0, min(1.0, ((px - x0) * dx + (py - y0) * dy) / l2))
    return math.hypot(px - (x0 + u * dx), py - (y0 + u * dy))


def compute_goalie_features(
    players_df: pd.DataFrame,
    pucks_df: pd.DataFrame,
    events_df: pd.DataFrame,
    fps: float = 59.94,
    attack_gx: dict[str, float] | None = None,
) -> dict:
    """Per-team goalie metrics for one rendered segment.

    attack_gx: team -> x of the net that team attacks (from events._infer_attack_nets).
    A team's goalie defends the opposite net.
    """
    tracks = _goalie_tracks(players_df)
    if attack_gx is None:
        try:
            import events as EV  # noqa: PLC0415

            attack_gx = EV._infer_attack_nets(players_df)
        except Exception:
            attack_gx = {}

    # Shots faced / goals against come from the OPPONENT's events.
    # Every GOAL pairs with a SHOT_ATTEMPT(_SOG) — do NOT also append GOAL rows
    # (that double-counted every goal in shots_faced and inflated save%).
    # Blocked shots never reach the goalie: exclude attempts followed by a
    # BLOCKED_SHOT (attributed to the nearest preceding attempt).
    shots = {"HOME": [], "AWAY": []}   # per-shot dicts
    goals_against = {"HOME": 0, "AWAY": 0}
    if events_df is not None and len(events_df) and {"event", "team", "t"}.issubset(events_df.columns):
        _sa_all = events_df[events_df["event"] == "SHOT_ATTEMPT"][["t", "team"]]
        _blocked_ts: set[float] = set()
        for _, br in events_df[events_df["event"] == "BLOCKED_SHOT"].iterrows():
            t_b = float(br.get("t", 0.0))
            prior = _sa_all[(_sa_all["t"] <= t_b) & (_sa_all["t"] >= t_b - 0.9)]
            if len(prior):
                _blocked_ts.add(round(float(prior["t"].max()), 3))
        for _, er in events_df.iterrows():
            ev = str(er.get("event", ""))
            sub = str(er.get("subtype", "") or "")
            shooter = str(er.get("team", "") or "")
            if shooter not in ("HOME", "AWAY"):
                continue
            defender = "AWAY" if shooter == "HOME" else "HOME"
            t_ev = float(er.get("t", 0.0))
            if ev == "SHOT_ATTEMPT" and ("_SOG" in sub or sub.endswith("SOG")):
                if round(t_ev, 3) in _blocked_ts:
                    continue  # blocked before reaching the crease
                # Shot location = goal-line intercept (x_end/y_end), not release point:
                # a point release at |y|=30 can still be a cross-crease shot on net.
                xe, ye = er.get("x_end_ft"), er.get("y_end_ft")
                sx = float(xe) if xe is not None and np.isfinite(float(xe)) else float(er.get("x_ft", np.nan))
                sy = float(ye) if ye is not None and np.isfinite(float(ye)) else float(er.get("y_ft", np.nan))
                shots[defender].append({"t": t_ev, "x": sx, "y": sy, "meta": str(er.get("meta", "") or "")})
            elif ev == "GOAL":
                goals_against[defender] += 1

    teams_out: dict[str, dict] = {}
    for tm in ("HOME", "AWAY"):
        g_tracks = tracks.get(tm, [])
        atk = attack_gx.get(tm)
        # Goalies defend the net their team does NOT attack.
        def_net_x = -float(atk) if atk is not None else (NET_X if tm == "AWAY" else -NET_X)
        faced = shots.get(tm, [])

        # Skating volume + post-to-post movement per goalie track.
        total_ft = 0.0
        n_tracks = 0
        ppt_moves = 0
        for tr in g_tracks:
            n_tracks += 1
            xs = tr["foot_x_ft"].to_numpy(dtype=float)
            ys = tr["foot_y_ft"].to_numpy(dtype=float)
            ts = tr["t"].to_numpy(dtype=float)
            order = np.argsort(ts)
            xs, ys, ts = xs[order], ys[order], ts[order]
            good = np.isfinite(xs) & np.isfinite(ys)
            xs, ys, ts = xs[good], ys[good], ts[good]
            if len(xs) < 2:
                continue
            d = np.hypot(np.diff(xs), np.diff(ys))
            dt = np.diff(ts)
            valid = (dt > 0.0) & (dt <= 0.5)
            total_ft += float(d[valid].sum())
            # Post-to-post: sign flip of y relative to net while |x| deep in own end
            own_end = (xs < 0) if def_net_x < 0 else (xs > 0)
            deep = np.abs(xs) >= 70.0
            side = np.sign(ys)
            flips = np.where((own_end & deep)[:-1] & (own_end & deep)[1:] & (side[:-1] * side[1:] < 0))[0]
            ppt_moves += int(len(flips))

        # Per-shot geometry: depth, lateral offset, goalie-to-shot distance.
        depths, lats, g2s, screens = [], [], [], []
        for s in faced:
            # nearest-in-time position across this team's goalie tracks
            pos = None
            best_dt = 1e9
            for tr in g_tracks:
                if not len(tr):
                    continue
                ts = tr["t"].to_numpy(dtype=float)
                i = int(np.argmin(np.abs(ts - s["t"])))
                dt = abs(float(ts[i]) - s["t"])
                if dt < best_dt:
                    best_dt = dt
                    pos = (float(tr.iloc[i]["foot_x_ft"]), float(tr.iloc[i]["foot_y_ft"]))
            if pos is None or best_dt > 1.0:
                continue
            gx_p, gy_p = pos
            sx, sy = s["x"], s["y"]
            if not (np.isfinite(sx) and np.isfinite(sy)):
                continue
            # Depth = how far in front of the goal line the goalie sits (net at +-89).
            depth = abs(def_net_x) - abs(gx_p) if (gx_p * def_net_x) > 0 else 0.0
            depths.append(max(0.0, float(depth)))
            lats.append(abs(gy_p - sy))
            g2s.append(math.hypot(gx_p - sx, gy_p - sy))
            # Screens: shooting-team skaters in the corridor goalie<->shot.
            try:
                import events as EV  # noqa: PLC0415

                pl_f = players_df[players_df["frame"] == int(round(s["t"] * fps))]
                if len(pl_f):
                    shooter_team = "AWAY" if tm == "HOME" else "HOME"
                    n_scr = EV._count_screens(pl_f, (sx, sy), shooter_team, -1, def_net_x)
                    screens.append(float(n_scr))
            except Exception:
                pass

        n_faced = len(faced)
        teams_out[tm] = {
            "goalie_tracks": n_tracks,
            "shots_faced": n_faced,
            "goals_against": goals_against.get(tm, 0),
            "save_pct_est": round(1.0 - goals_against.get(tm, 0) / n_faced, 3) if n_faced else None,
            "avg_crease_depth_ft": round(float(np.mean(depths)), 1) if depths else None,
            "avg_lateral_to_shot_ft": round(float(np.mean(lats)), 1) if lats else None,
            "avg_goalie_dist_to_shot_ft": round(float(np.mean(g2s)), 1) if g2s else None,
            "avg_screens_per_shot": round(float(np.mean(screens)), 2) if screens else None,
            "total_skate_ft": round(total_ft, 0),
            "path_ft_per_shot": round(total_ft / n_faced, 0) if n_faced else None,
            "post_to_post_moves": ppt_moves,
        }
    return {"teams": teams_out}


def main() -> None:
    """Dev helper: compute goalie features from a cache dir's CSVs."""
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--csv-dir", required=True, type=Path)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()
    d = args.csv_dir
    players = pd.read_csv(d / "players.csv")
    pucks = pd.read_csv(d / "pucks.csv") if (d / "pucks.csv").exists() else pd.DataFrame()
    events = pd.read_csv(d / "events.csv") if (d / "events.csv").exists() else pd.DataFrame()
    fps = 59.94
    if len(players) and "frame" in players.columns:
        df_ = np.diff(np.sort(players["frame"].unique()))
        live = df_[df_ <= 16]
        if len(live):
            fps = 60.0 / float(np.median(live))
    import events as EV  # noqa: PLC0415

    agx = EV._infer_attack_nets(players)
    stats = compute_goalie_features(players, pucks, events, fps=fps, attack_gx=agx)
    out = args.out or d / "goalie_stats.json"
    out.write_text(json.dumps(stats, indent=2))
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
