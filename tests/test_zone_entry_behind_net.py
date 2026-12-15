"""Regression: skater already behind the net must not emit ZONE_ENTRY (CHI@FLA clip1)."""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "hockey_research"))
import events as EV  # noqa: E402


def _synthetic_behind_net_scene() -> tuple[pd.DataFrame, pd.DataFrame]:
    """HOME attacks -89; skater+puck sit at x≈-94 (behind net) — must not count as entry."""
    pl_rows, pk_rows = [], []
    # HOME goalie at +89, AWAY goalie at -89 so attack_gx HOME→-89
    for f, t in [(100, 1.0), (102, 1.033), (104, 1.067)]:
        pl_rows.append({"frame": f, "t": t, "track_id": 1, "team": "HOME", "role_cid": 3,
                        "foot_x_ft": 89.0, "foot_y_ft": 0.0, "player_id": "HOME_G"})
        pl_rows.append({"frame": f, "t": t, "track_id": 2, "team": "AWAY", "role_cid": 3,
                        "foot_x_ft": -89.0, "foot_y_ft": 0.0, "player_id": "AWAY_G"})
        pl_rows.append({"frame": f, "t": t, "track_id": 8, "team": "HOME", "role_cid": 4,
                        "foot_x_ft": -94.0, "foot_y_ft": 3.0 - 0.1 * (f - 100), "player_id": "HOME_S08"})
        pk_rows.append({"frame": f, "t": t, "x_ft": -93.5, "y_ft": 7.0, "score": 0.6})
    return pd.DataFrame(pl_rows), pd.DataFrame(pk_rows)


def test_no_zone_entry_behind_net():
    pl, pk = _synthetic_behind_net_scene()
    ev = EV.detect_events(pl, pk)
    ents = ev[ev["event"] == "ZONE_ENTRY"] if len(ev) else ev
    assert len(ents) == 0, f"false ZONE_ENTRY emitted: {ents.to_dict(orient='records')}"


if __name__ == "__main__":
    test_no_zone_entry_behind_net()
    print("ok")
