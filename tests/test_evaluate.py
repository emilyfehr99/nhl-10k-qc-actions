"""Scoreboard checks. These test matching rules, not detector accuracy."""
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "hockey_research"))
import evaluate as EVL  # noqa: E402


def _pbp():
    return {
        "homeTeam": {"id": 14, "abbrev": "TBL"},
        "awayTeam": {"id": 9, "abbrev": "OTT"},
        "plays": [
            {"eventId": 1, "typeDescKey": "shot-on-goal", "timeInPeriod": "18:13",
             "periodDescriptor": {"number": 3}, "homeTeamDefendingSide": "left",
             "details": {"eventOwnerTeamId": 9, "xCoord": -80, "yCoord": 0}},
            {"eventId": 2, "typeDescKey": "blocked-shot", "timeInPeriod": "18:10",
             "periodDescriptor": {"number": 3},
             "details": {"eventOwnerTeamId": 9, "shootingPlayerId": 1, "blockingPlayerId": 2}},
            {"eventId": 3, "typeDescKey": "giveaway", "timeInPeriod": "10:00",
             "periodDescriptor": {"number": 1},
             "details": {"eventOwnerTeamId": 14}},
        ],
    }


def test_blocked_shot_owner_is_compared_as_shooter():
    events = pd.DataFrame([{
        "frame": 10, "t": 5.0, "event": "BLOCKED_SHOT", "subtype": "BY_#2",
        "team": "HOME", "meta": "",
    }])
    preds, _ = EVL.predictions(events)
    assert preds[0]["type"] == "blocked-shot"
    assert preds[0]["team"] == "AWAY"


def test_giveaway_prediction_flips_to_nhl_owner():
    events = pd.DataFrame([{
        "frame": 10, "t": 5.0, "event": "TURNOVER", "subtype": "GIVEAWAY #4",
        "team": "AWAY", "meta": "",
    }])
    preds, _ = EVL.predictions(events)
    assert preds[0]["type"] == "giveaway"
    assert preds[0]["team"] == "HOME"


def test_scorebug_synth_goal_is_not_scored():
    events = pd.DataFrame([{
        "frame": 10, "t": 5.0, "event": "GOAL", "subtype": "", "team": "AWAY",
        "meta": "synth=scorebug,score=4",
    }])
    preds, excluded = EVL.predictions(events)
    assert preds == []
    assert excluded[0]["reason"] == "scorebug_synth"


def test_one_prediction_cannot_claim_two_truth_events():
    preds = [
        {"type": "shot-on-goal", "team": "AWAY", "t": 10.0},
    ]
    truth = [
        {"type": "shot-on-goal", "team": "AWAY", "t_video": 10.2},
        {"type": "shot-on-goal", "team": "AWAY", "t_video": 11.0},
    ]
    got = EVL.match_events(preds, truth)
    assert got["by_type"]["shot-on-goal"]["tp"] == 1
    assert got["by_type"]["shot-on-goal"]["fn"] == 1
    assert got["by_type"]["shot-on-goal"]["fp"] == 0


def test_clock_maps_only_visible_period_events():
    truth = EVL.truth_events(_pbp())
    rows = [{"t": 12.0, "clock": 107}]  # 20:00 - 18:13 = 107s remaining
    mapped, unmapped = EVL.map_visible_truth(truth, rows, clip_period=3)
    assert [m["event_id"] for m in mapped] == [1]
    assert any(u["event_id"] == 3 and u["reason"] == "other_period" for u in unmapped)
    assert any(u["event_id"] == 2 and u["reason"] == "clock_not_visible" for u in unmapped)


def test_prediction_outside_clock_window_is_not_scored():
    preds = [{"type": "goal", "team": "AWAY", "t": 50.0}]
    rows = [{"t": 1.0, "clock": 110}, {"t": 20.0, "clock": 107}]
    scored, unscored = EVL.split_scored_predictions(preds, rows)
    assert scored == []
    assert unscored[0]["reason"] == "outside_clock_window"


def test_sprite_error_withheld_until_time_alignment_is_verified():
    got = EVL.sprite_errors(
        [{"onIce": {}}], None, None,
        video_goal_t=19.0, sprite_goal_frame=0,
        orientation_ok=True, alignment_verified=False,
    )
    assert got["reported"] is False
    assert got["reason"] == "time_alignment_not_verified"


def test_orientation_requires_matching_goal_sign():
    sprite = [{"onIce": {"1": {"x": 120.0, "y": 510.0}}}]  # about x=-90 ft
    bad = EVL.verify_orientation({"period": 3, "home_defending_side": "left", "x": 80, "y": 0}, sprite)
    good = EVL.verify_orientation({"period": 3, "home_defending_side": "left", "x": -80, "y": 0}, sprite)
    assert bad["sign_agrees"] is False
    assert good["sign_agrees"] is True
