#!/usr/bin/env python3
"""Regression: shot+goal must auto-fire from detect_events with correct attack-net team.

Ported from weights/hockey (SJS@VGK wide-snap failure mode).
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "hockey_research"))
import events as EV  # noqa: E402


def _synthetic_wide_snap_goal() -> tuple[pd.DataFrame, pd.DataFrame]:
    """AWAY attacks +89. Puck approaches wide (y≈-18), then snaps into mouth."""
    fps = 30.0
    frames = list(range(0, 60, 2))
    pl_rows = []
    for f in frames:
        t = f / fps
        pl_rows += [
            {"frame": f, "t": t, "track_id": 2, "team": "AWAY", "role_cid": 4, "player_id": "AWAY_S01",
             "foot_x_ft": 72.0, "foot_y_ft": -18.0, "x1": 0, "y1": 0, "x2": 10, "y2": 10},
            {"frame": f, "t": t, "track_id": 24, "team": "HOME", "role_cid": 4, "player_id": "HOME_S01",
             "foot_x_ft": 78.0, "foot_y_ft": -12.0, "x1": 0, "y1": 0, "x2": 10, "y2": 10},
            {"frame": f, "t": t, "track_id": 10, "team": "AWAY", "role_cid": 3, "player_id": "AWAY_G1",
             "foot_x_ft": -88.0, "foot_y_ft": 0.0, "x1": 0, "y1": 0, "x2": 10, "y2": 10},
            {"frame": f, "t": t, "track_id": 23, "team": "HOME", "role_cid": 3, "player_id": "HOME_G1",
             "foot_x_ft": 88.0, "foot_y_ft": 0.0, "x1": 0, "y1": 0, "x2": 10, "y2": 10},
        ]
    pl = pd.DataFrame(pl_rows)

    pk_rows = []
    for i, f in enumerate(range(0, 20, 2)):
        pk_rows.append({"frame": f, "t": f / fps, "x_ft": 60.0 + i * 1.2, "y_ft": -16.0, "score": 0.6, "px": 0.0, "py": 0.0})
    xs = [73.1, 76.1, 79.2, 82.3, 85.4]
    ys = [-19.0, -17.9, -16.8, -15.7, -20.9]
    for i, f in enumerate(range(20, 30, 2)):
        pk_rows.append({"frame": f, "t": f / fps, "x_ft": xs[i], "y_ft": ys[i], "score": 0.7, "px": 0.0, "py": 0.0})
    pk_rows.append({"frame": 30, "t": 30 / fps, "x_ft": 93.3, "y_ft": -3.3, "score": 0.8, "px": 0.0, "py": 0.0})
    pk_rows.append({"frame": 32, "t": 32 / fps, "x_ft": 92.5, "y_ft": -2.8, "score": 0.8, "px": 0.0, "py": 0.0})
    return pl, pd.DataFrame(pk_rows)


def test_auto_goal_wide_snap_team():
    pl, pk = _synthetic_wide_snap_goal()
    agx = {"HOME": -89.0, "AWAY": 89.0}
    ev = EV.detect_events(pl, pk, attack_gx_override=agx)
    assert len(ev), "detect_events returned no events"
    goals = ev[ev["event"] == "GOAL"]
    shots = ev[ev["event"] == "SHOT_ATTEMPT"]
    assert len(shots) >= 1, f"missing auto SHOT_ATTEMPT: {ev['event'].tolist()}"
    assert len(goals) >= 1, f"missing auto GOAL: {ev['event'].tolist()}"
    assert str(goals.iloc[-1]["team"]) == "AWAY"
    assert str(shots.iloc[-1]["team"]) == "AWAY"
    gt = float(goals.iloc[-1]["t"])
    bad_blk = ev[(ev["event"] == "BLOCKED_SHOT") & ((gt - ev["t"]).between(0.0, 1.6))]
    assert len(bad_blk) == 0, f"false BLOCKED_SHOT before GOAL: {bad_blk}"


if __name__ == "__main__":
    test_auto_goal_wide_snap_team()
    print("PASS test_auto_goal_events")
