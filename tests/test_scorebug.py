import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "hockey_research"))
import scorebug as SB  # noqa: E402


def _rows(seq):
    return [{"frame": int(t * 60), "t": t, "away": a, "home": h, "clock": c} for t, a, h, c in seq]


def _goal(t, team):
    return {"frame": int(t * 60), "t": t, "event": "GOAL", "subtype": "", "team": team, "track_id": 1,
            "x_ft": 89.0, "y_ft": 0.0, "x_start_ft": 80.0, "y_start_ft": 0.0, "x_end_ft": 89.0,
            "y_end_ft": 0.0, "meta": ""}


# ANA@SEA 6382534389112: puck buried in a crease scrum, SEA bug flips 0->1 after the replays.
ANA_SEA = _rows([(6.5, None, 0, 1061), (7.0, None, 0, 1060), (7.5, None, 0, 1060), (8.0, None, 0, 1059),
                 (8.5, None, None, 1059), (10.0, None, 0, 1059), (20.0, 0, 0, 1059), (20.5, 0, None, 1059),
                 (21.0, None, 1, 1059), (21.5, None, 1, 1059)])


def test_scorebug_adds_hidden_puck_goal_at_clock_freeze():
    ch = SB.score_changes(ANA_SEA)
    assert [(c["team"], c["score"]) for c in ch] == [("HOME", 1)]
    ev, added = SB.reconcile_goals(pd.DataFrame(), ch, ANA_SEA, 59.94)
    g = ev[ev["event"] == "GOAL"]
    assert len(g) == 1 and g.iloc[0]["team"] == "HOME"
    assert 7.5 <= float(g.iloc[0]["t"]) <= 8.0
    assert (ev["event"] == "SHOT_ATTEMPT").sum() == 1


def test_scorebug_reteams_detected_goal_instead_of_duplicating():
    ch = SB.score_changes(ANA_SEA)
    ev, added = SB.reconcile_goals(pd.DataFrame([_goal(7.9, "AWAY")]), ch, ANA_SEA, 59.94)
    g = ev[ev["event"] == "GOAL"]
    assert len(g) == 1 and g.iloc[0]["team"] == "HOME" and not added


def test_scorebug_drops_replay_goal_in_same_stoppage():
    # NJD@TBL 6382635914112: TBL 2->3, clock frozen at 3:43; detector re-fired on the replay at 41.7s.
    rows = _rows([(14.0, 5, 2, 226), (16.0, 5, 2, 224), (17.0, 5, 2, 223), (18.0, 5, 2, 223),
                  (25.0, 5, 3, 223), (26.0, 5, 3, 223)])
    ch = SB.score_changes(rows)
    ev, _ = SB.reconcile_goals(pd.DataFrame([_goal(41.7, "HOME")]), ch, rows, 59.94)
    g = ev[ev["event"] == "GOAL"]
    assert len(g) == 1 and float(g.iloc[0]["t"]) < 20.0


def test_scorebug_keeps_later_goal_after_clock_resumes():
    rows = _rows([(16.0, 5, 2, 224), (17.0, 5, 2, 223), (25.0, 5, 3, 223), (30.0, 5, 3, 223),
                  (35.0, 5, 3, 210), (40.0, 5, 3, 205)])
    ch = SB.score_changes(rows)
    ev, _ = SB.reconcile_goals(pd.DataFrame([_goal(41.7, "HOME")]), ch, rows, 59.94)
    assert (ev["event"] == "GOAL").sum() == 2


def test_scorebug_ignores_single_misread_and_noise():
    rows = _rows([(0.0, 2, 1, 100), (0.5, 2, 1, 99), (1.0, 8, 1, 99), (1.5, 2, 1, 98), (2.0, 2, 7, 98),
                  (2.5, 2, 1, 97)])
    assert SB.score_changes(rows) == []


def test_scorebug_tokens_merge_abbrev_and_score():
    assert SB._team_tok("MTL 2", SB._names("MTL")) == "MTL"
    assert SB._team_tok("TB", SB._names("TBL")) == "TB"
    assert SB._team_tok("MTLX", SB._names("MTL")) is None
    assert SB._clock_secs("7.9") == 7.9 and SB._clock_secs("17:39") == 1059


def test_scorebug_rejects_sog_row_steps_while_clock_runs():
    # NYI@PIT full game: OCR read the SOG row (6, 7, ...) as scores; SOG ticks during live play.
    rows = _rows([(t, 6 + (t >= 5.0), 5, 700 - int(t)) for t in [x * 0.5 for x in range(0, 20)]])
    assert SB.score_changes(rows) == []


def test_scorebug_condensed_edit_jump_counts_as_goal():
    # Condensed game: goal at clock 997, edit cuts to the next faceoff with the clock already running.
    rows = _rows([(30.0, None, 0, 1000), (31.0, None, 0, 999), (32.0, None, 0, 997), (33.0, None, 1, 980),
                  (33.5, None, 1, 979), (34.0, None, 1, 979), (34.5, None, 1, 978)])
    ch = SB.score_changes(rows)
    assert [(c["team"], c["score"]) for c in ch] == [("HOME", 1)]


def test_scorebug_drops_unclaimed_goal_when_bug_readable_after():
    rows = _rows([(t, 1, 2, 900 - int(t)) for t in range(0, 120)])
    ev, _ = SB.reconcile_goals(pd.DataFrame([_goal(40.0, "AWAY")]), [], rows, 59.94)
    assert (ev["event"] == "GOAL").sum() == 0


def test_scorebug_parses_merged_pit_bug_tokens():
    assert SB._team_in_tok("NYI OPIT1", SB._names("PIT"))[0] == "PIT"
    assert SB._team_in_tok("NYI OPIT1", SB._names("NYI"))[0] == "NYI"
    assert SB._team_in_tok("NYI 2PIT 3", SB._names("PIT")) == ("PIT", 5, 10)
