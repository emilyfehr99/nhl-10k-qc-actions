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
