"""Play-log consistency regressions from MTL@TOR 6382393991112.

- Team-less PUCK_BATTLE round-tripped through CSV printed "nan" as its team.
- A shot labeled SOG at release and blocked 0.17s later stayed SOG in the log.
- Blocked attempts showed an xG the analytics (Fenwick) never count.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "hockey_research"))
import events as EV  # noqa: E402
from render_modern import _format_event_editorial  # noqa: E402


def test_battle_nan_team_shows_both_teams():
    row = pd.Series({"event": "PUCK_BATTLE", "subtype": "OPEN_ICE_BATTLE", "team": np.nan, "meta": "dur=0.67s,n=2"})
    team, title, stat = _format_event_editorial(row)
    assert team == "HOME/AWAY" and "nan" not in f"{team}{title}{stat}"
    team, _, _ = _format_event_editorial(row, {"HOME": "TOR", "AWAY": "MTL"})
    assert team == "TOR/MTL"


def test_nan_team_on_other_events_is_blank():
    row = pd.Series({"event": "FACEOFF", "subtype": np.nan, "team": np.nan, "meta": np.nan})
    assert _format_event_editorial(row) == ("", "Faceoff", "")


def test_block_rewrites_release_outcome():
    events = [
        {"t": 6.34, "event": "SHOT_ATTEMPT", "subtype": "SLOT_SHOT_SOG", "team": "HOME",
         "meta": "outcome=SOG,xG=0.087,v=68mph"},
        {"t": 6.34, "event": "GOALIE_SCREEN", "subtype": "1_SKATER", "team": "HOME", "meta": ""},
    ]
    EV._mark_shot_blocked(events, 6.34, "HOME")
    assert events[0]["subtype"] == "SLOT_SHOT_BLOCKED"
    assert events[0]["meta"].startswith("outcome=BLOCKED")


def test_block_does_not_touch_other_shot():
    events = [{"t": 5.0, "event": "SHOT_ATTEMPT", "subtype": "SLOT_SHOT_SOG", "team": "HOME", "meta": "outcome=SOG"}]
    EV._mark_shot_blocked(events, 6.34, "HOME")
    assert events[0]["subtype"] == "SLOT_SHOT_SOG"


def test_blocked_shot_stat_has_no_xg():
    row = pd.Series({"event": "SHOT_ATTEMPT", "subtype": "SLOT_SHOT_BLOCKED", "team": "HOME",
                     "meta": "outcome=BLOCKED,xG=0.087,v=68mph"})
    _, title, stat = _format_event_editorial(row)
    assert title == "Slot Shot" and stat == "BLOCKED · 68 mph"


def test_goal_vetoed_when_first_observed_puck_is_wide_of_the_post():
    """MTL@DET: interpolated samples crossed the line; the next detection was at y=7 (around the post)."""
    import numpy as np
    xs = np.array([-84.8, -86.4, -88.0, -88.3, -91.3, -91.9])
    ys = np.array([2.1, 2.5, 0.95, 1.0, 7.1, 9.5])
    ts = np.array([5.84, 5.91, 5.97, 6.04, 6.11, 6.17])
    obs = np.array([True, True, False, False, True, True])
    assert EV._puck_went_wide_after(xs, ys, ts, obs, 2, -89.0)


def test_goal_kept_when_observed_puck_stays_in_the_mouth():
    """MTL@DET real goal: observed (87.5,-0.3) -> (89.2,-0.7) -> (90.9,-1.2)."""
    import numpy as np
    xs = np.array([81.6, 87.5, 89.2, 90.9, 92.0])
    ys = np.array([-8.9, -0.3, -0.7, -1.2, -1.5])
    ts = np.array([16.65, 16.75, 16.82, 16.88, 16.95])
    obs = np.array([False, True, True, True, False])
    assert not EV._puck_went_wide_after(xs, ys, ts, obs, 2, 89.0)
