"""Board-mounted cameras must not survive as skater tracks."""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "hockey_research"))
import rink_tracker as RT  # noqa: E402


def test_prune_squat_static_board_camera():
    """CHI@FLA near-board cam: aspect≈0.5, y≈15, almost static → dropped."""
    rows = []
    for i in range(40):
        t = i / 30.0
        rows.append({
            "frame": i * 2, "t": t, "track_id": 15, "team": "HOME", "role_cid": 4,
            "x1": 500.0, "y1": 560.0, "x2": 620.0, "y2": 620.0,  # aspect 0.5
            "foot_x_ft": -35.0 + 0.02 * i, "foot_y_ft": 15.0 + 0.01 * i,
            "player_id": "HOME_S15",
        })
        # Real skater control
        rows.append({
            "frame": i * 2, "t": t, "track_id": 1, "team": "AWAY", "role_cid": 4,
            "x1": 200.0, "y1": 300.0, "x2": 280.0, "y2": 420.0,  # aspect 1.5
            "foot_x_ft": -10.0 + 0.8 * i, "foot_y_ft": 5.0,
            "player_id": "AWAY_S01",
        })
    out = RT.prune_board_fixture_tracks(pd.DataFrame(rows))
    assert 15 not in set(out["track_id"]), "board cam survived prune"
    assert 1 in set(out["track_id"]), "real skater was pruned"


def test_keep_crease_goalie_wide_box():
    rows = []
    for i in range(30):
        rows.append({
            "frame": i, "t": i / 30.0, "track_id": 3, "team": "HOME", "role_cid": 3,
            "x1": 100.0, "y1": 350.0, "x2": 220.0, "y2": 460.0,
            "foot_x_ft": 89.0, "foot_y_ft": 0.5,
            "player_id": "HOME_G1",
        })
    out = RT.prune_board_fixture_tracks(pd.DataFrame(rows))
    assert 3 in set(out["track_id"])


if __name__ == "__main__":
    test_prune_squat_static_board_camera()
    test_keep_crease_goalie_wide_box()
    print("ok")
