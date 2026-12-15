"""Blackout goals must use puck-gap flight mph, not a hardcoded 55."""
from __future__ import annotations

import re
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "hockey_research"))
import events as EV  # noqa: E402


def test_blackout_shot_speed_from_puck_flight():
    """Puck last seen at x=66 then 0.35s gap to mouth → ~45+ mph, not 55 flat / 8ft crease."""
    frames_pre = [(f, f / 60.0) for f in range(0, 120, 2)]
    pl_rows = []
    for f, t in frames_pre + [(200, 200 / 60.0), (220, 220 / 60.0)]:
        pl_rows += [
            {"frame": f, "t": t, "track_id": 1, "team": "HOME", "role_cid": 3,
             "foot_x_ft": 89.0, "foot_y_ft": 0.0, "player_id": "HOME_G"},
            {"frame": f, "t": t, "track_id": 2, "team": "AWAY", "role_cid": 3,
             "foot_x_ft": -89.0, "foot_y_ft": 0.0, "player_id": "AWAY_G"},
            {"frame": f, "t": t, "track_id": 10, "team": "AWAY", "role_cid": 4,
             "foot_x_ft": 70.0, "foot_y_ft": 2.0, "player_id": "AWAY_S10"},
            {"frame": f, "t": t, "track_id": 20, "team": "HOME", "role_cid": 4,
             "foot_x_ft": 40.0, "foot_y_ft": 10.0, "player_id": "HOME_S20"},
        ]
    pk_rows = []
    # Approach from NZ into OZ carrying
    for f, t in frames_pre:
        x = 40.0 + (f / 120.0) * 26.0  # → ~66
        pk_rows.append({"frame": f, "t": t, "x_ft": x, "y_ft": 2.0, "score": 0.85})
    # Blackout gap then reappear in mouth
    pk_rows.append({"frame": 200, "t": 200 / 60.0, "x_ft": 89.5, "y_ft": -1.0, "score": 0.7})
    pk_rows.append({"frame": 220, "t": 220 / 60.0, "x_ft": 90.0, "y_ft": -0.5, "score": 0.7})

    ev = EV.detect_events(
        pd.DataFrame(pl_rows), pd.DataFrame(pk_rows),
        attack_gx_override={"HOME": -89.0, "AWAY": 89.0},
    )
    shots = ev[ev["event"] == "SHOT_ATTEMPT"] if len(ev) else ev
    assert len(shots) >= 1, f"missing shot: {ev.to_dict(orient='records') if len(ev) else []}"
    meta = str(shots.iloc[0]["meta"])
    m = re.search(r"v=([0-9.]+)mph", meta)
    assert m, meta
    mph = float(m.group(1))
    # 66→89 over ~0.35–1.3s gap ⇒ not the old hardcoded 55 with dist=8
    assert mph != 55.0 or "dist=8ft" not in meta.replace(" ", "")
    d_m = re.search(r"dist=([0-9.]+)ft", meta)
    dist = float(d_m.group(1)) if d_m else 0
    assert dist >= 15.0, f"release collapsed to crease: {meta}"
    assert 25.0 <= mph <= 102.0, meta


if __name__ == "__main__":
    test_blackout_shot_speed_from_puck_flight()
    print("ok")
