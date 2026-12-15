"""Teleport cleaner must not delete stick-possession landings (ghost PASS regression)."""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "hockey_research"))
import events as EV  # noqa: E402


def test_clean_keeps_stick_landing_after_coast_jump():
    """155 ft/s jump into a stick touch must keep the landing frame."""
    pk = pd.DataFrame([
        {"frame": 0, "t": 0.00, "x_ft": 23.0, "y_ft": 22.0, "score": 0.5},
        {"frame": 10, "t": 0.17, "x_ft": 8.0, "y_ft": 1.3, "score": 0.5},  # ~155 ft/s
        {"frame": 12, "t": 0.20, "x_ft": 7.5, "y_ft": 1.2, "score": 0.5},
        {"frame": 40, "t": 0.90, "x_ft": -5.0, "y_ft": 14.0, "score": 0.5},
    ])
    pl = pd.DataFrame([
        {"frame": 10, "t": 0.17, "track_id": 2, "team": "HOME", "role_cid": 4,
         "foot_x_ft": 8.2, "foot_y_ft": 1.5},
        {"frame": 12, "t": 0.20, "track_id": 2, "team": "HOME", "role_cid": 4,
         "foot_x_ft": 7.7, "foot_y_ft": 1.4},
        {"frame": 40, "t": 0.90, "track_id": 2, "team": "HOME", "role_cid": 4,
         "foot_x_ft": -5.2, "foot_y_ft": 14.1},
        {"frame": 0, "t": 0.00, "track_id": 9, "team": "HOME", "role_cid": 4,
         "foot_x_ft": 22.5, "foot_y_ft": 22.0},
    ])
    out = EV._clean_puck_track(pk, players=pl)
    assert 10 in set(out["frame"].astype(int)), f"stick landing dropped: {out.to_dict()}"


if __name__ == "__main__":
    test_clean_keeps_stick_landing_after_coast_jump()
    print("ok")
