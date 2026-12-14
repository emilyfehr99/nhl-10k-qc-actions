"""Rink-plane tactical hockey systems detector.

Operates on homography-projected player coordinates (foot_x_ft, foot_y_ft) and puck (x_ft, y_ft)
in NHL rink feet (x in [-100, 100], y in [-42.5, 42.5]).

Detects:
  - Zone state (OZ / NZ / DZ) & attacking direction
  - Neutral-zone forecheck / trap structure: 1-2-2, 1-3-1, 2-1-2, 1-4
  - Defensive-zone coverage: Box+1 / Collapsing, Man-on-Man, Hybrid Zone
  - Offensive-zone structure: Overload, Umbrella (1-3-1), Low Cycle (2-1-2)
  - Transition / odd-man rushes: Breakaway, 2-on-1, 3-on-2
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def _cluster_x_layers(xs: np.ndarray, gap_ft: float = 10.0) -> list[int]:
    """Group sorted skater x-depths (front-to-back) into tactical layers (e.g. [1, 2, 2] -> '1-2-2')."""
    if len(xs) == 0:
        return []
    s = np.sort(xs)
    layers: list[list[float]] = [[float(s[0])]]
    for v in s[1:]:
        if float(v) - layers[-1][-1] > gap_ft:
            layers.append([float(v)])
        else:
            layers[-1].append(float(v))
    return [len(g) for g in layers]


def classify_frame_system(
    players_df: pd.DataFrame,
    puck_xy: tuple[float, float] | None = None,
) -> dict:
    """Classify tactical system on a single frame from rink-plane skater coordinates."""
    skaters = players_df[players_df["role_cid"] == 4].dropna(subset=["foot_x_ft", "foot_y_ft"])
    home = skaters[skaters["team"] == "HOME"][["foot_x_ft", "foot_y_ft"]].to_numpy(dtype=np.float64)
    away = skaters[skaters["team"] == "AWAY"][["foot_x_ft", "foot_y_ft"]].to_numpy(dtype=np.float64)

    if len(home) < 3 or len(away) < 3:
        return {"zone": "UNK", "off_system": "INSUFFICIENT", "def_system": "INSUFFICIENT", "rush": "NONE", "n_home": len(home), "n_away": len(away)}

    # Reference x-centroid (puck if available, else all skaters)
    ref_x = float(puck_xy[0]) if (puck_xy is not None and np.isfinite(puck_xy[0])) else float(skaters["foot_x_ft"].mean())
    ref_y = float(puck_xy[1]) if (puck_xy is not None and np.isfinite(puck_xy[1])) else float(skaters["foot_y_ft"].mean())

    # Determine zone: |x| > 25 is end zone, |x| <= 25 is neutral zone
    if abs(ref_x) <= 25.0:
        zone = "NZ"
    else:
        zone = "END_L" if ref_x < -25.0 else "END_R"

    # Determine defending team in end zone (team with goalie near that net, else team closer to that goal line)
    goal_x = -89.0 if ref_x < 0 else 89.0
    goalies = players_df[players_df["role_cid"] == 3].dropna(subset=["foot_x_ft"])
    def_team = None
    if len(goalies):
        near_g = goalies.iloc[(goalies["foot_x_ft"] - goal_x).abs().argmin()]
        if abs(float(near_g["foot_x_ft"]) - goal_x) < 25.0 and str(near_g["team"]) in ("HOME", "AWAY"):
            def_team = str(near_g["team"])
    if def_team is None:
        def_team = "HOME" if abs(float(home[:, 0].mean()) - goal_x) < abs(float(away[:, 0].mean()) - goal_x) else "AWAY"

    def_pts = home if def_team == "HOME" else away
    off_pts = away if def_team == "HOME" else home
    sign = 1.0 if goal_x < 0 else -1.0  # +1 means attacking toward -100, so depth from goal_x is sign*(x - goal_x)

    # 1) Strength state (5v5, PP/PK, 4v4, 3v3) & NZ forecheck / trap structure
    n_off, n_def = len(off_pts), len(def_pts)
    strength = f"{n_off}v{n_def}"
    is_pp = (n_off >= 4 and n_def <= n_off - 1)

    def_depths = sign * (def_pts[:, 0] - goal_x)  # small = deep near own net, large = F1 high forechecker
    gap = 7.5 if (is_pp and zone != "NZ") else 10.0
    layers = _cluster_x_layers(-def_depths, gap_ft=gap)  # front-to-back (F1 first)
    layer_str = "-".join(str(k) for k in layers)

    # 2) Rush / Odd-man check (attackers vs defenders within 55 ft of goal_x)
    att_in = int(np.sum(sign * (off_pts[:, 0] - goal_x) < 55.0))
    def_in = int(np.sum(sign * (def_pts[:, 0] - goal_x) < 55.0))
    rush = "NONE"
    if zone != "NZ" and att_in > def_in and def_in <= 2:
        if att_in == 1 and def_in == 0:
            rush = "BREAKAWAY"
        else:
            rush = f"{att_in}-on-{def_in}"

    # 3) Defensive-zone / PK / NZ coverage
    dists = np.linalg.norm(def_pts[:, None, :] - off_pts[None, :, :], axis=2)
    mean_man_dist = float(dists.min(axis=1).mean())
    in_house = int(np.sum(np.hypot(def_pts[:, 0] - goal_x, def_pts[:, 1]) < 24.0))
    if zone == "NZ":
        nz_map = {
            "1-2-2": "NZ_1-2-2_LOCK",
            "1-3-1": "NZ_1-3-1_TRAP",
            "2-1-2": "NZ_2-1-2_PRESS",
            "1-4": "NZ_1-4_TRAP",
            "1-1-3": "NZ_1-1-3_LWL",
            "2-3": "NZ_2-3_AGGRESSIVE",
        }
        def_sys = nz_map.get(layer_str, f"NZ_TRAP({layer_str})")
    elif is_pp and n_def == 3:
        def_sys = "PK_TRIANGLE"
    elif is_pp and n_def == 4:
        def_sys = "PK_DIAMOND" if layer_str == "1-2-1" else ("PK_BOX" if layer_str == "2-2" else "PK_WEDGE_PLUS_1")
    elif in_house >= 4:
        def_sys = "COLLAPSING_HOUSE"
    elif mean_man_dist <= 7.5:
        def_sys = "SWARM_MAN_ON_MAN"
    else:
        def_sys = "BOX_PLUS_1" if in_house >= 3 else "HYBRID_ZONE"

    # 4) Offensive-zone / PP / Breakout setup
    strong_side = int(np.sum(np.sign(off_pts[:, 1]) == np.sign(ref_y))) if abs(ref_y) > 4.0 else 0
    high_point = int(np.sum(sign * (off_pts[:, 0] - goal_x) > 48.0))
    net_front = int(np.sum(np.hypot(off_pts[:, 0] - goal_x, off_pts[:, 1]) < 14.0))
    if zone == "NZ":
        off_sys = "NZ_TRANSITION"
    elif is_pp:
        off_sys = "PP_1-3-1_UMBRELLA" if high_point == 1 else ("PP_OVERLOAD" if strong_side >= 3 else "PP_SPREAD_2-1-2")
    elif strong_side >= 3 and n_off >= 4:
        off_sys = "OVERLOAD"
    elif high_point == 1 and n_off >= 4:
        off_sys = "UMBRELLA_1-3-1"
    elif net_front >= 1 and high_point >= 2:
        off_sys = "HIGH_LOW_SCREEN"
    else:
        off_sys = "LOW_CYCLE_2-1-2"

    return {
        "zone": zone,
        "strength": strength,
        "def_team": def_team,
        "def_system": def_sys,
        "off_system": off_sys,
        "rush": rush,
        "layers": layer_str,
        "mean_man_dist_ft": round(mean_man_dist, 2),
        "def_in_house": in_house,
        "strong_side_att": strong_side,
        "n_home": len(home),
        "n_away": len(away),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv-dir", required=True)
    args = ap.parse_args()
    d = Path(args.csv_dir)
    pl = pd.read_csv(d / "players.csv")
    pk = pd.read_csv(d / "pucks.csv") if (d / "pucks.csv").exists() else pd.DataFrame()

    rows = []
    for f, g in pl.groupby("frame"):
        p_xy = None
        if len(pk) and (pk["frame"] == f).any():
            p0 = pk[pk["frame"] == f].sort_values("score", ascending=False).iloc[0]
            if np.isfinite(p0.get("x_ft", np.nan)) and np.isfinite(p0.get("y_ft", np.nan)):
                p_xy = (float(p0["x_ft"]), float(p0["y_ft"]))
        rows.append({"frame": int(f), **classify_frame_system(g, p_xy)})

    out = pd.DataFrame(rows)
    out.to_csv(d / "systems.csv", index=False)
    print(f"wrote {d / 'systems.csv'} ({len(out)} frames)")
    print("def_system:", out["def_system"].value_counts().to_dict())
    print("off_system:", out["off_system"].value_counts().to_dict())
    print("rush:", out["rush"].value_counts().to_dict())


if __name__ == "__main__":
    main()
