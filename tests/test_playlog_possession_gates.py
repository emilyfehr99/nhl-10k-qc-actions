"""Regressions for possession-gated zone/shot failures (CHI@FLA visual audit)."""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "hockey_research"))
import events as EV  # noqa: E402


def _goalies_and_skaters(frames, home_gx=89.0, away_gx=-89.0):
    rows = []
    for f, t in frames:
        rows += [
            {"frame": f, "t": t, "track_id": 1, "team": "HOME", "role_cid": 3,
             "foot_x_ft": home_gx, "foot_y_ft": 0.0, "player_id": "HOME_G"},
            {"frame": f, "t": t, "track_id": 2, "team": "AWAY", "role_cid": 3,
             "foot_x_ft": away_gx, "foot_y_ft": 0.0, "player_id": "AWAY_G"},
        ]
    return rows


def test_no_shot_when_only_defenders_near_puck():
    """Clip3: puck toward HOME net with only HOME skaters nearby must not become AWAY SOG."""
    frames = [(f, f / 30.0) for f in range(0, 40, 2)]
    pl_rows = _goalies_and_skaters(frames, home_gx=89.0, away_gx=-89.0)
    for f, t in frames:
        # HOME defenders near crease; AWAY far away
        pl_rows.append({"frame": f, "t": t, "track_id": 10, "team": "HOME", "role_cid": 4,
                        "foot_x_ft": 72.0, "foot_y_ft": 2.0, "player_id": "HOME_S10"})
        pl_rows.append({"frame": f, "t": t, "track_id": 20, "team": "AWAY", "role_cid": 4,
                        "foot_x_ft": 40.0, "foot_y_ft": 20.0, "player_id": "AWAY_S20"})
    pk_rows = []
    for i, (f, t) in enumerate(frames):
        # Toward HOME net but finishes WIDE (clip3: never crosses mouth)
        pk_rows.append({"frame": f, "t": t, "x_ft": 70.0 + i * 1.15, "y_ft": 1.0 + i * 0.35, "score": 0.55})
    pk_rows[-1]["x_ft"] = 88.5
    pk_rows[-1]["y_ft"] = 8.0  # wide of mouth
    ev = EV.detect_events(pd.DataFrame(pl_rows), pd.DataFrame(pk_rows),
                          attack_gx_override={"HOME": -89.0, "AWAY": 89.0})
    shots = ev[ev["event"] == "SHOT_ATTEMPT"] if len(ev) else ev
    away_shots = shots[shots["team"] == "AWAY"] if len(shots) else shots
    assert len(away_shots) == 0, f"false AWAY shot: {away_shots.to_dict(orient='records')}"


def test_dump_in_uses_releaser_team():
    """AWAY rims puck into HOME OZ → DUMP_IN team is AWAY, not HOME."""
    frames = [(f, f / 30.0) for f in range(0, 30, 2)]
    pl_rows = _goalies_and_skaters(frames, home_gx=89.0, away_gx=-89.0)
    for f, t in frames:
        pl_rows.append({"frame": f, "t": t, "track_id": 8, "team": "AWAY", "role_cid": 4,
                        "foot_x_ft": -18.0, "foot_y_ft": 22.0, "player_id": "AWAY_S08"})
        pl_rows.append({"frame": f, "t": t, "track_id": 9, "team": "HOME", "role_cid": 4,
                        "foot_x_ft": 10.0, "foot_y_ft": 5.0, "player_id": "HOME_S09"})
    # puck crosses -25 at high speed along boards (dump)
    pk_rows = []
    xs = [-10, -14, -18, -22, -24.5, -27, -30, -33, -36, -39, -42, -45, -48, -51, -54]
    for i, (f, t) in enumerate(frames):
        pk_rows.append({"frame": f, "t": t, "x_ft": xs[i], "y_ft": 24.0, "score": 0.8})
    ev = EV.detect_events(pd.DataFrame(pl_rows), pd.DataFrame(pk_rows),
                          attack_gx_override={"HOME": -89.0, "AWAY": 89.0})
    dumps = ev[(ev["event"] == "ZONE_ENTRY") & (ev["subtype"] == "DUMP_IN")] if len(ev) else ev
    assert len(dumps) >= 1, f"missing DUMP_IN: {ev.to_dict(orient='records') if len(ev) else []}"
    assert str(dumps.iloc[0]["team"]) == "AWAY", dumps.iloc[0].to_dict()


if __name__ == "__main__":
    test_no_shot_when_only_defenders_near_puck()
    test_dump_in_uses_releaser_team()
    print("ok")
