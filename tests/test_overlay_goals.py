"""The goal-overlay command is a pure game → clip list, then one render."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "hockey_research"))

import overlay_goals as OG  # noqa: E402


def test_goal_rows_keep_only_highlights():
    pbp = {
        "homeTeam": {"abbrev": "PIT"},
        "awayTeam": {"abbrev": "TBL"},
        "plays": [
            {"typeDescKey": "goal", "eventId": 10, "timeInPeriod": "09:41",
             "periodDescriptor": {"number": 1}, "details": {"highlightClip": 111}},
            {"typeDescKey": "goal", "eventId": 11, "timeInPeriod": "12:00",
             "periodDescriptor": {"number": 2}, "details": {}},
            {"typeDescKey": "shot-on-goal", "eventId": 12, "details": {"highlightClip": 222}},
        ],
    }
    rows = OG.goal_rows(pbp)
    assert len(rows) == 1
    assert rows[0]["clip_id"] == 111
    assert rows[0]["home"] == "PIT" and rows[0]["away"] == "TBL"
    assert rows[0]["period"] == 1 and rows[0]["clock"] == "09:41"


def test_render_command_is_the_full_highlight_at_working_width():
    cmd = OG.render_command(
        video=Path("/tmp/c/source.mp4"),
        nframes=2500,
        home="PIT",
        away="TBL",
        cache=Path("/tmp/c/cache"),
        out=Path("/tmp/c/overlay.mp4"),
        reuse=True,
    )
    assert "--end" in cmd and cmd[cmd.index("--end") + 1] == "2500"
    assert cmd[cmd.index("--work-width") + 1] == "960"
    assert "--fast" in cmd and "--reuse-cache" in cmd
    assert cmd[cmd.index("--stride") + 1] == "2"
    assert cmd[cmd.index("--batch-size") + 1] == "2"
    assert cmd[cmd.index("--home") + 1] == "PIT"
    assert "--skip-render" not in cmd
