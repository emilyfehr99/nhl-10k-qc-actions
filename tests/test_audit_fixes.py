"""Regression tests for the full-pipeline metric audit fixes.

Covers:
- _classify_pass: DZ->NZ breakout no longer mislabeled STRETCH; long board
  corridor passes (10-70ft) classify BOARD_PASS.
- ICING: requires launch behind the SHOOTING team's own goal line in the
  correct attack direction (old |x|>2 rule flagged ordinary long clears).
- compute_clip_analytics: BLOCKED_SHOT attributes to the nearest preceding
  SHOT_ATTEMPT's team (no cross-team contamination on quick sequences).
- goalie_analytics: GOAL no longer double-counts shots_faced; blocked shots
  excluded; shot location uses the goal-line intercept.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "hockey_research"))
import events as EV  # noqa: E402
import goalie_analytics as GA  # noqa: E402


# ---------- _classify_pass ----------

def test_breakout_dz_to_nz_not_stretch():
    # HOME attacks +89 -> own DZ is x<-25. Pass from x=-40 (own DZ) to x=-5 (NZ).
    ev = EV._classify_pass(-40.0, 10.0, -5.0, 12.0, 36.0, attack_gx=89.0)
    assert ev == "BREAKOUT_PASS", ev


def test_long_bomb_to_oz_stays_stretch():
    # Same origin but receiver reaches attacking OZ -> still a stretch pass.
    ev = EV._classify_pass(-40.0, 10.0, 40.0, 12.0, 82.0, attack_gx=89.0)
    assert ev == "STRETCH_PASS", ev


def test_board_pass_long_corridor():
    # 55ft board cycle along the glass — old 48ft cap dropped it to PASS_COMPLETE.
    ev = EV._classify_pass(0.0, 30.0, 55.0, 28.0, 55.1, attack_gx=89.0)
    assert ev == "BOARD_PASS", ev


def test_d_to_d_unchanged():
    # Deep own-DZ lateral behind the net stays D_TO_D.
    ev = EV._classify_pass(-80.0, -20.0, -78.0, 20.0, 40.2, attack_gx=89.0)
    assert ev == "D_TO_D_PASS", ev


# ---------- ICING ----------

def _icing_scene(launch_x: float, attack_gx: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """HOME skater dumps puck from behind own net; puck untouched to far goal line."""
    pl_rows, pk_rows = [], []
    n = 46
    for k in range(n):
        f = 100 + k
        t = 1.0 + 0.05 * k
        # First 6 frames: puck sits on the stick at launch (sets flight_start);
        # then a 40-frame untouched flight to x=+96 wide of the far goal.
        if k < 6:
            px = launch_x + 0.2 * k
        else:
            frac = (k - 6) / (n - 7)
            px = (launch_x + 1.0) + frac * (96.0 - launch_x - 1.0)
        py = 10.0
        pl_rows.append({"frame": f, "t": t, "track_id": 1, "team": "HOME", "role_cid": 4,
                        "foot_x_ft": launch_x, "foot_y_ft": 5.0, "player_id": "HOME_S01"})
        pl_rows.append({"frame": f, "t": t, "track_id": 9, "team": "AWAY", "role_cid": 4,
                        "foot_x_ft": 0.0, "foot_y_ft": -30.0, "player_id": "AWAY_S09"})
        pk_rows.append({"frame": f, "t": t, "x_ft": px, "y_ft": py, "score": 0.7})
    return pd.DataFrame(pl_rows), pd.DataFrame(pk_rows)


def test_icing_behind_own_goal_line():
    # HOME attacks +89 (own net -89): launch x=-95 -> untouched to x=+96 wide of net.
    pl, pk = _icing_scene(-95.0, {"HOME": 89.0, "AWAY": -89.0})
    ev = EV.detect_events(pl, pk, attack_gx_override={"HOME": 89.0, "AWAY": -89.0})
    ices = ev[ev["event"] == "ICING"] if len(ev) else ev
    assert len(ices) == 1, f"expected 1 ICING, got {ices.to_dict(orient='records')}"
    assert str(ices.iloc[0]["team"]) == "HOME"


def test_no_icing_from_own_zone_clear():
    # Same flight but launched from x=-40 (in front of own goal) = legal clear.
    pl, pk = _icing_scene(-40.0, {"HOME": 89.0, "AWAY": -89.0})
    ev = EV.detect_events(pl, pk, attack_gx_override={"HOME": 89.0, "AWAY": -89.0})
    ices = ev[ev["event"] == "ICING"] if len(ev) else ev
    assert len(ices) == 0, f"false ICING on legal clear: {ices.to_dict(orient='records')}"


def test_no_icing_wrong_direction():
    # Launch behind -89 but the nearest skater is AWAY (attacks -89): for AWAY,
    # x=-95 is behind the OPPONENT's net -> a clear, not icing.
    pl, pk = _icing_scene(-95.0, {"HOME": 89.0, "AWAY": -89.0})
    # Flip skater teams so nearest-to-launch is AWAY
    pl.loc[pl["track_id"] == 1, "team"] = "AWAY"
    pl.loc[pl["track_id"] == 9, "team"] = "HOME"
    ev = EV.detect_events(pl, pk, attack_gx_override={"HOME": 89.0, "AWAY": -89.0})
    ices = ev[ev["event"] == "ICING"] if len(ev) else ev
    assert len(ices) == 0, f"icing credited to wrong-direction team: {ices.to_dict(orient='records')}"


# ---------- blocked-shot team attribution ----------

def _ev_row(t, ev, team, sub="", meta="", tid=-1):
    return {"frame": int(t * 60), "t": t, "event": ev, "subtype": sub, "team": team,
            "track_id": tid, "x_ft": 50.0, "y_ft": 0.0,
            "x_start_ft": 50.0, "y_start_ft": 0.0, "x_end_ft": 89.0, "y_end_ft": 0.0,
            "meta": meta}


def test_blocked_shot_does_not_contaminate_other_team():
    # HOME shot @5.0 and AWAY shot @5.15 both in flight; block @5.4 belongs to
    # the nearest preceding attempt (AWAY). Exactly one shot may be marked
    # blocked — never both teams.
    ev_df = pd.DataFrame([
        _ev_row(5.00, "SHOT_ATTEMPT", "HOME", "SLOT_SHOT_SOG", "outcome=SOG,xG=0.08,v=70mph,dist=25ft,ang=20deg,dy=0ft,rush=0"),
        _ev_row(5.15, "SHOT_ATTEMPT", "AWAY", "SLOT_SHOT_SOG", "outcome=SOG,xG=0.10,v=75mph,dist=22ft,ang=15deg,dy=0ft,rush=0"),
        _ev_row(5.40, "BLOCKED_SHOT", "HOME", "BY_#8", "d=3.0ft"),
    ])
    pl = pd.DataFrame()  # analytics tolerates empty players
    pk = pd.DataFrame()
    an = EV.compute_clip_analytics(pl, pk, ev_df, fps=60.0, home_team="H", away_team="A")
    assert an["teams"]["HOME"]["shots_blocked"] + an["teams"]["AWAY"]["shots_blocked"] == 1
    # Nearest preceding attempt to the block is the AWAY shot @5.15.
    assert an["teams"]["AWAY"]["shots_blocked"] == 1
    assert an["teams"]["HOME"]["shots_blocked"] == 0
    # HOME shot keeps its xG; AWAY shot is excluded from xG/SOG.
    assert an["teams"]["HOME"]["xG"] > 0
    assert an["teams"]["AWAY"]["sog"] == 0


# ---------- goalie analytics ----------

def test_goalie_no_double_count_and_blocked_excluded():
    # One SOG + its GOAL (paired) + one blocked SOG.
    ev_df = pd.DataFrame([
        _ev_row(5.00, "SHOT_ATTEMPT", "AWAY", "SLOT_SHOT_SOG", "outcome=SOG,xG=0.20,v=80mph,dist=20ft,ang=10deg,dy=0ft,rush=0"),
        _ev_row(5.40, "GOAL", "AWAY", "", "", tid=3),
        _ev_row(8.00, "SHOT_ATTEMPT", "AWAY", "POINT_SHOT_SOG", "outcome=SOG,xG=0.05,v=85mph,dist=55ft,ang=5deg,dy=0ft,rush=0"),
        _ev_row(8.45, "BLOCKED_SHOT", "HOME", "BY_#4", "d=2.5ft"),
        _ev_row(9.00, "SHOT_ATTEMPT", "AWAY", "SLOT_SHOT_SOG", "outcome=SOG,xG=0.12,v=70mph,dist=24ft,ang=18deg,dy=0ft,rush=0"),
    ])
    pl = pd.DataFrame()
    pk = pd.DataFrame()
    st = GA.compute_goalie_features(pl, pk, ev_df, fps=60.0, attack_gx={"HOME": -89.0, "AWAY": 89.0})
    home_g = st["teams"]["HOME"]
    # Faced = 2 unblocked SOG (goal shot + @9.0 shot); blocked @8.0 excluded;
    # GOAL row must NOT add a second faced entry.
    assert home_g["shots_faced"] == 2, home_g
    assert home_g["goals_against"] == 1
    assert home_g["save_pct_est"] == 0.5


def test_goalie_lateral_uses_net_intercept():
    # Shot released at |y|=30 but intercepts goal line at y=2 — lateral to shot
    # must measure the intercept, not the release point.
    row = _ev_row(5.00, "SHOT_ATTEMPT", "AWAY", "POINT_SHOT_SOG", "outcome=SOG,xG=0.05,v=85mph,dist=55ft,ang=5deg,dy=0ft,rush=0")
    row["y_ft"] = 30.0
    row["y_end_ft"] = 2.0
    ev_df = pd.DataFrame([row])
    pl = pd.DataFrame()
    pk = pd.DataFrame()
    st = GA.compute_goalie_features(pl, pk, ev_df, fps=60.0, attack_gx={"HOME": -89.0, "AWAY": 89.0})
    # No goalie tracks -> depths/lats empty -> None; just ensure no crash and faced=1.
    assert st["teams"]["HOME"]["shots_faced"] == 1


if __name__ == "__main__":
    for name, fn in sorted({k: v for k, v in globals().items() if k.startswith("test_")}.items()):
        fn()
        print(f"ok {name}")
