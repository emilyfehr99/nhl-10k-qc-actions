"""Cache-light regressions for overlay play-log bugs (passes, D_TO_D, zone PASS, twins, ghosts)."""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "hockey_research"))

import events as EV  # noqa: E402
import render_modern as RM  # noqa: E402
import rink_tracker as RT  # noqa: E402


def _players(rows: list[dict]) -> pd.DataFrame:
    return pd.DataFrame(rows)


def test_classify_pass_dtd_requires_deep_dz_not_oz_point_band():
    # Attack left (-89): own DZ is +x. Deep DZ lateral → D_TO_D
    assert EV._classify_pass(55.0, -18.0, 52.0, 18.0, 36.0, attack_gx=-89.0) == "D_TO_D_PASS"
    # OZ lateral across ice → royal road, not D_TO_D
    assert EV._classify_pass(-40.0, -18.0, -42.0, 18.0, 36.0, attack_gx=-89.0) == "ROYAL_ROAD_PASS"
    # Advancing out of DZ depth → BREAKOUT not D_TO_D
    assert EV._classify_pass(60.0, -20.0, 35.0, 20.0, 45.0, attack_gx=-89.0) == "BREAKOUT_PASS"


def test_pass_zone_entry_via_pass():
    events = []

    def emit(frame, t, ev, sub, team, tid, x, y, meta="", x_start=None, y_start=None, x_end=None, y_end=None):
        events.append({"event": ev, "subtype": sub, "team": team})

    holder = {"t": -99.0}
    # HOME attacks +89: NZ→OZ pass
    EV._maybe_pass_zone_entry(emit, 100, 1.5, "HOME", 3, 10.0, 40.0, 0.0, 5.0, 89.0, holder)
    assert any(e["event"] == "ZONE_ENTRY" and e["subtype"] == "PASS" for e in events)
    assert holder["t"] == 1.5
    # Cooldown blocks duplicate
    n = len(events)
    EV._maybe_pass_zone_entry(emit, 110, 1.8, "HOME", 3, 10.0, 40.0, 0.0, 5.0, 89.0, holder)
    assert len(events) == n


def test_pass_endpoint_labels_use_slots_not_colliding_hash():
    pl = _players([
        {"track_id": 4, "player_id": "HOME_S02", "frame": 1, "t": 0.0, "team": "HOME",
         "role_cid": 4, "foot_x_ft": 0.0, "foot_y_ft": 0.0},
        {"track_id": 10, "player_id": "HOME_S05", "frame": 1, "t": 0.0, "team": "HOME",
         "role_cid": 4, "foot_x_ft": 1.0, "foot_y_ft": 1.0},
    ])
    a = EV._pass_endpoint_label(pl, 4)
    b = EV._pass_endpoint_label(pl, 10)
    assert a == "S02" and b == "S05"
    assert a != b


def test_contested_short_pass_seeds_last_touch_and_emits():
    """Board-pressure: margin 0.6 at dist 3.5 should still allow teammate pass chain."""
    frames = []
    # Two HOME skaters; puck moves from A to B over 0.4s / 20ft (~34 mph)
    for i, (f, t, px, py, near_tid) in enumerate([
        (0, 0.00, -50.0, -10.0, 1),
        (2, 0.04, -50.0, -10.0, 1),
        (4, 0.08, -50.0, -10.0, 1),
        (20, 0.40, -32.0, 8.0, 2),
        (22, 0.44, -32.0, 8.0, 2),
        (24, 0.48, -32.0, 8.0, 2),
    ]):
        frames.append({"frame": f, "t": t, "x_ft": px, "y_ft": py, "score": 0.8})
    pk = pd.DataFrame(frames)
    pl_rows = []
    for f, t in [(0, 0.0), (2, 0.04), (4, 0.08), (20, 0.40), (22, 0.44), (24, 0.48)]:
        # tid1 near first puck, tid2 near second; AWAY far
        pl_rows += [
            {"frame": f, "t": t, "track_id": 1, "team": "HOME", "role_cid": 4,
             "player_id": "HOME_S01", "foot_x_ft": -50.0, "foot_y_ft": -10.0,
             "x1": 0, "y1": 0, "x2": 40, "y2": 80, "L": 80.0, "a": 140, "b_lab": 140, "max_iou": 0.0},
            {"frame": f, "t": t, "track_id": 2, "team": "HOME", "role_cid": 4,
             "player_id": "HOME_S02", "foot_x_ft": -32.0, "foot_y_ft": 8.0,
             "x1": 50, "y1": 0, "x2": 90, "y2": 80, "L": 82.0, "a": 140, "b_lab": 140, "max_iou": 0.0},
            {"frame": f, "t": t, "track_id": 9, "team": "AWAY", "role_cid": 4,
             "player_id": "AWAY_S01", "foot_x_ft": -41.0, "foot_y_ft": -1.0,
             "x1": 100, "y1": 0, "x2": 140, "y2": 80, "L": 160.0, "a": 140, "b_lab": 140, "max_iou": 0.0},
            # Goalies for attack inference
            {"frame": f, "t": t, "track_id": 3, "team": "HOME", "role_cid": 3,
             "player_id": "HOME_G1", "foot_x_ft": 89.0, "foot_y_ft": 0.0,
             "x1": 200, "y1": 0, "x2": 240, "y2": 60, "L": 80.0, "a": 140, "b_lab": 140, "max_iou": 0.0},
            {"frame": f, "t": t, "track_id": 4, "team": "AWAY", "role_cid": 3,
             "player_id": "AWAY_G1", "foot_x_ft": -89.0, "foot_y_ft": 0.0,
             "x1": 300, "y1": 0, "x2": 340, "y2": 60, "L": 160.0, "a": 140, "b_lab": 140, "max_iou": 0.0},
        ]
    pl = pd.DataFrame(pl_rows)
    ev = EV.detect_events(pl, pk, attack_gx_override={"HOME": -89.0, "AWAY": 89.0})
    passes = ev[ev["event"].astype(str).str.contains("PASS", na=False)] if len(ev) else ev
    assert len(passes) >= 1, f"expected pass, got {ev.to_dict('records') if len(ev) else []}"
    assert not any(str(s).split("->")[0] == str(s).split("->")[-1] for s in passes["subtype"].astype(str))


def test_twin_track_merge_and_bridge_suppress():
    rows = []
    for f in range(0, 40, 2):
        rows.append({
            "frame": f, "t": f / 60.0, "track_id": 3, "team": "HOME", "role_cid": 4,
            "foot_x_ft": 10.0, "foot_y_ft": 5.0, "x1": 100, "y1": 100, "x2": 140, "y2": 200,
            "L": 90.0, "max_iou": 0.0, "bridged": 0,
        })
        rows.append({
            "frame": f, "t": f / 60.0, "track_id": 22, "team": "HOME", "role_cid": 4,
            "foot_x_ft": 10.0 + 3.2, "foot_y_ft": 5.1, "x1": 105, "y1": 102, "x2": 145, "y2": 202,
            "L": 91.0, "max_iou": 0.0, "bridged": 0,
        })
    df = pd.DataFrame(rows)
    out = RT.merge_persistent_twin_tracks(df, max_median_ft=4.0, min_co_frames=8)
    assert out["track_id"].nunique() == 1

    # Bridged ghost over real
    g = pd.DataFrame([
        {"frame": 1, "track_id": 1, "team": "HOME", "role_cid": 4,
         "foot_x_ft": 0.0, "foot_y_ft": 0.0, "x1": 0, "y1": 0, "x2": 40, "y2": 80,
         "L": 90.0, "max_iou": 0.1},
        {"frame": 1, "track_id": 2, "team": "AWAY", "role_cid": 4,
         "foot_x_ft": 0.5, "foot_y_ft": 0.2, "x1": 2, "y1": 2, "x2": 42, "y2": 82,
         "L": np.nan, "max_iou": np.nan},
    ])
    g2 = RT.suppress_bridged_over_real(g)
    assert set(g2["track_id"]) == {1}


def test_filter_drawable_skips_nan_lab_ghosts():
    df = pd.DataFrame([
        {"track_id": 1, "L": 90.0, "max_iou": 0.0, "bridged": 0,
         "x1": 0, "y1": 0, "x2": 10, "y2": 20, "role_cid": 4, "team": "HOME",
         "foot_x_ft": 0, "foot_y_ft": 0, "foot_x_px": 0, "foot_y_px": 0},
        {"track_id": 2, "L": np.nan, "max_iou": np.nan, "bridged": 1,
         "x1": 0, "y1": 0, "x2": 10, "y2": 20, "role_cid": 4, "team": "AWAY",
         "foot_x_ft": 0, "foot_y_ft": 0, "foot_x_px": 0, "foot_y_px": 0},
    ])
    out = RM._filter_drawable_players(df)
    assert list(out["track_id"]) == [1]


def test_dedup_world_ft_merges_4ft_twins():
    df = pd.DataFrame([
        {"x1": 0, "y1": 0, "x2": 50, "y2": 100, "foot_x_ft": 0.0, "foot_y_ft": 0.0, "team": "HOME"},
        {"x1": 5, "y1": 5, "x2": 55, "y2": 105, "foot_x_ft": 3.5, "foot_y_ft": 0.2, "team": "HOME"},
    ])
    out = RT._dedup_frame_dets(df, iou_thr=0.9, world_dup_ft=3.8)
    assert len(out) == 1


def test_crease_goalie_not_assigned_by_pad_lab():
    """FLA-style light goalie pads at -89 must stay HOME when HOME D sit deeper."""
    rows = []
    # HOME defenders deeper toward -89; AWAY attackers shallower; light-pad goalie Lab like AWAY
    for f in range(0, 40):
        rows.append({
            "frame": f, "t": f / 60.0, "track_id": 99, "team": "AWAY", "role_cid": 3,
            "foot_x_ft": -86.0, "foot_y_ft": 1.0, "L": 145.0, "a": 130.0, "b_lab": 128.0,
        })
        for i, (tm, x) in enumerate([
            ("HOME", -78.0), ("HOME", -72.0), ("HOME", -68.0),
            ("AWAY", -55.0), ("AWAY", -48.0), ("AWAY", -42.0),
        ]):
            rows.append({
                "frame": f, "t": f / 60.0, "track_id": 10 + i, "team": tm, "role_cid": 4,
                "foot_x_ft": x, "foot_y_ft": float(i - 2), "L": 75.0 if tm == "HOME" else 150.0,
                "a": 150.0 if tm == "HOME" else 130.0, "b_lab": 128.0,
            })
    df = pd.DataFrame(rows)
    out = RT.correct_crease_goalie_teams(df)
    g = out[(out["track_id"] == 99) & (out["role_cid"] == 3)]
    assert (g["team"] == "HOME").all()
    agx = EV._infer_attack_nets(out)
    assert agx.get("HOME") == 89.0 and agx.get("AWAY") == -89.0


def test_crease_siege_does_not_hand_the_net_to_the_attackers():
    """Attackers living on the goal line must not become the crease owner.

    Structured frames: AWAY is the last man by a wide margin. The later siege
    puts HOME on the line, a few feet past AWAY — a pooled median would flip
    the goalie and credit AWAY with the goal.
    """
    rows = []
    f = 0
    for _ in range(24):
        rows.append({"frame": f, "t": f / 60, "track_id": 3, "team": "HOME", "role_cid": 3,
                     "foot_x_ft": -86.0, "foot_y_ft": 0.5, "L": 160.0, "a": 128.0, "b_lab": 128.0})
        rows.append({"frame": f, "t": f / 60, "track_id": 1, "team": "AWAY", "role_cid": 4,
                     "foot_x_ft": -80.0, "foot_y_ft": -2.0, "L": 150.0, "a": 128.0, "b_lab": 128.0})
        rows.append({"frame": f, "t": f / 60, "track_id": 2, "team": "HOME", "role_cid": 4,
                     "foot_x_ft": -58.0, "foot_y_ft": 4.0, "L": 80.0, "a": 150.0, "b_lab": 128.0})
        f += 2
    for _ in range(40):
        rows.append({"frame": f, "t": f / 60, "track_id": 3, "team": "HOME", "role_cid": 3,
                     "foot_x_ft": -86.0, "foot_y_ft": 0.5, "L": 160.0, "a": 128.0, "b_lab": 128.0})
        rows.append({"frame": f, "t": f / 60, "track_id": 2, "team": "HOME", "role_cid": 4,
                     "foot_x_ft": -84.0, "foot_y_ft": 3.0, "L": 80.0, "a": 150.0, "b_lab": 128.0})
        rows.append({"frame": f, "t": f / 60, "track_id": 1, "team": "AWAY", "role_cid": 4,
                     "foot_x_ft": -78.0, "foot_y_ft": -4.0, "L": 150.0, "a": 128.0, "b_lab": 128.0})
        f += 2
    df = pd.DataFrame(rows)
    out = RT.correct_crease_goalie_teams(df)
    g = out[(out["track_id"] == 3) & (out["role_cid"] == 3)]
    assert (g["team"] == "AWAY").all()
    agx = EV._infer_attack_nets(out)
    assert agx.get("HOME") == -89.0 and agx.get("AWAY") == 89.0


def _siege_rows(with_upper: bool) -> pd.DataFrame:
    """ANA@SJS: SJS (HOME, teal) sieges +89 the whole clip, deeper than the ANA D.

    The ANA goalie's upper-body Lab matches ANA skaters (measured 129/137/129 vs 137/137/129);
    skater depth alone votes HOME owns the crease and flips the goal to ANA.
    """
    up = {"HOME": (96.0, 122.0, 120.0), "AWAY": (134.0, 141.0, 131.0), "G": (131.0, 139.0, 130.0)}
    rows = []
    for f in range(0, 120, 2):
        g = {"frame": f, "t": f / 60, "track_id": 13, "team": "HOME", "role_cid": 3,
             "foot_x_ft": 86.0, "foot_y_ft": 0.5, "L": 129.0, "a": 137.0, "b_lab": 129.0}
        rows.append(g | (dict(zip(("L_up", "a_up", "b_up"), up["G"])) if with_upper else {}))
        for i, (tm, x, y) in enumerate([("HOME", 88.0, -3.0), ("HOME", 84.0, 5.0), ("HOME", 70.0, -8.0),
                                        ("AWAY", 76.0, 2.0), ("AWAY", 72.0, -5.0), ("AWAY", 60.0, 9.0)]):
            r = {"frame": f, "t": f / 60, "track_id": 20 + i, "team": tm, "role_cid": 4,
                 "foot_x_ft": x, "foot_y_ft": y, "L": 80.0 if tm == "HOME" else 142.0,
                 "a": 121.0 if tm == "HOME" else 136.0, "b_lab": 120.0 if tm == "HOME" else 129.0}
            rows.append(r | (dict(zip(("L_up", "a_up", "b_up"), up[tm])) if with_upper else {}))
    return pd.DataFrame(rows)


def test_crease_goalie_upper_lab_beats_attacker_siege():
    out = RT.correct_crease_goalie_teams(_siege_rows(with_upper=True))
    assert (out[(out["track_id"] == 13) & (out["role_cid"] == 3)]["team"] == "AWAY").all()
    agx = EV._infer_attack_nets(_siege_rows(with_upper=True))
    assert agx == {"HOME": 89.0, "AWAY": -89.0}


def test_crease_goalie_falls_back_to_depth_without_upper_lab():
    assert RT.crease_defenders_from_goalie_lab(_siege_rows(with_upper=False)) is None


def test_crease_goalie_upper_lab_ambiguous_defers():
    df = _siege_rows(with_upper=True)
    gm = df["role_cid"] == 3
    df.loc[gm, ["L_up", "a_up", "b_up"]] = (115.0, 131.0, 125.0)
    assert RT.crease_defenders_from_goalie_lab(df) is None


def test_playlog_shows_pass_route_and_does_not_truncate_nhl_ids():
    row = pd.Series({
        "event": "PASS_COMPLETE", "subtype": "S02->S05", "team": "HOME",
        "meta": "len=22ft", "t": 1.2, "track_id": 4,
    })
    team, title, stat = RM._format_event_editorial(row, team_names={"HOME": "CHI"})
    assert team == "CHI"
    assert "S02 → S05" in title
    assert "22" in stat
    # Shot-offset track ids collapse; real NHL ids do not.
    assert RM._clean_tid(1007) == 7
    assert RM._clean_tid(8476462) == 8476462
    shot = pd.Series({
        "event": "SHOT_ATTEMPT", "subtype": "SLOT_SHOT_SOG", "team": "AWAY",
        "meta": "outcome=SOG,xG=0.082,v=71mph", "t": 4.0, "track_id": 3,
    })
    _, stitle, sstat = RM._format_event_editorial(shot, team_names={"AWAY": "FLA"})
    assert stitle == "Slot Shot"
    assert sstat.startswith("SOG")
    assert "xG 0.082" in sstat


def test_colliding_primaries_split_away_to_black():
    h, a = RM.matchup_colors("FLA", "CHI")
    assert h == RM.NHL_TEAM_COLORS["FLA"]
    assert a == (17, 24, 39)
    h2, a2 = RM.matchup_colors("BOS", "TOR")
    assert a2 == RM.NHL_TEAM_COLORS["TOR"]
    assert h2 != a2


def test_playlog_card_is_a_small_sprite_and_caches():
    ev = pd.DataFrame([
        {"t": 0.4, "event": "PASS_COMPLETE", "subtype": "S02->S05", "team": "HOME", "meta": "len=18ft", "track_id": 2},
        {"t": 1.1, "event": "SHOT_ATTEMPT", "subtype": "SLOT_SHOT_SOG", "team": "HOME", "meta": "xG=0.11,v=68mph", "track_id": 5},
        {"t": 1.3, "event": "GOAL", "subtype": "", "team": "HOME", "meta": "", "track_id": 5},
    ])
    st = RM.RenderState()
    a = RM._draw_events_overlay((1280, 720), ev, 1.4, team_names={"HOME": "CHI", "AWAY": "FLA"}, state=st)
    b = RM._draw_events_overlay((1280, 720), ev, 2.0, team_names={"HOME": "CHI", "AWAY": "FLA"}, state=st)
    assert a is not None and b is not None
    sprite, origin = a
    assert sprite.shape[0] < 250 and sprite.shape[1] < 560
    assert origin[1] > 400
    assert b[0] is sprite  # same card while the 3s highlight is still hot


def test_classify_pass_never_dtd_in_attacking_oz():
    # Belt: even if in_dz logic regresses, emit path remaps OZ laterals away from D_TO_D
    assert EV._classify_pass(-76.0, 3.0, -77.0, 18.0, 15.0, attack_gx=-89.0) != "D_TO_D_PASS"


def _gold_vs_white(n: int = 200, seed: int = 0) -> pd.DataFrame:
    """NYI@PIT: PIT gold alternates (HOME, b≈165) vs NYI white (AWAY, b≈127); both spread
    widely in L from lighting, so the L-weighted split cuts lit vs shaded instead of teams."""
    rng = np.random.default_rng(seed)
    rows = []
    for tm, b in (("HOME", 165.0), ("AWAY", 127.0)):
        for i in range(n):
            rows.append({"frame": i, "track_id": (1 if tm == "HOME" else 2) * 100 + i % 5, "role_cid": 4,
                         "team": "HOME" if i % 2 else "AWAY", "true": tm,
                         "L": float(rng.uniform(75.0, 165.0)),
                         "a": 135.5 + rng.normal(0, 2), "b_lab": b + rng.normal(0, 6), "max_iou": 0.0})
    return pd.DataFrame(rows)


def test_team_lab_axis_separates_gold_from_white():
    df = _gold_vs_white()
    ax = RT.fit_team_lab_axis(df[["L", "a", "b_lab"]].to_numpy(dtype=np.float64))
    assert ax is not None and ax["home_c"][2] > ax["away_c"][2] + 25
    out = RT.reclassify_teams_by_lab(df)
    assert (out["team"] == out["true"]).mean() >= 0.98


def test_team_lab_axis_keeps_default_for_dark_vs_white():
    rng = np.random.default_rng(1)
    pts = np.vstack([np.column_stack([rng.normal(55, 8, 200), rng.normal(140, 3, 200), rng.normal(120, 3, 200)]),
                     np.column_stack([rng.normal(150, 8, 200), rng.normal(132, 3, 200), rng.normal(126, 3, 200)])])
    assert RT.fit_team_lab_axis(pts) is None
