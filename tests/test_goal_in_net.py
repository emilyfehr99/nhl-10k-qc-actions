import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "hockey_research"))
import events as EV  # noqa: E402
import full_game as FG  # noqa: E402


def _raw(pts):
    a = np.array(pts, dtype=float)
    return a[:, 1], a[:, 2], a[:, 0]


def test_raw_observed_drops_bridge_scores_marked_observed():
    """ANA@SJS 6382641432112 f922-f936: Viterbi bridge scores were marked observed.

    Those pixels sit on the goal-post padding, not the puck. A bridge score is not
    an in-net observation. A detector row with its own source stays.
    """
    pk = pd.DataFrame({
        "t": [15.38, 15.42, 15.45],
        "x_ft": [-92.9, -92.6, -86.8],
        "y_ft": [-2.1, -2.0, 2.8],
        "score": [0.45, 0.50, 0.99],
        "observed": [True, True, True],
    })
    xs, ys, ts = EV._raw_observed(pk)
    assert list(ts) == [15.45]
    pk["source"] = ["detection", "bridge", "detection"]
    xs, ys, ts = EV._raw_observed(pk)
    assert list(ts) == [15.38, 15.45]


def test_raw_observed_keeps_detections_cleaner_drops():
    # OTT@FLA 6382636383112: real in-net detections follow belief-filled samples; only observed rows count.
    pk = pd.DataFrame({
        "t": [11.38, 11.41, 11.44, 11.58],
        "x_ft": [-82.9, -84.1, -98.8, -93.2],
        "y_ft": [1.7, 0.8, -10.1, -3.6],
        "score": [0.5, 0.5, 0.6, 0.6],
        "observed": [False, False, True, True],
    })
    xs, ys, ts = EV._raw_observed(pk)
    assert list(ts) == [11.44, 11.58]


def test_in_net_reachable_entry_accepted():
    raw = _raw([(10.91, -75.2, 6.8), (11.44, -98.8, -10.1), (11.58, -93.2, -3.6), (11.78, -89.0, 1.8)])
    assert EV._puck_seen_in_net(raw, 11.91, -89.0)


def test_teleport_into_net_not_laundered_by_next_detection():
    # Condensed NYI@PIT t=373.7: 158 ft/s jump in, edge wobble to |y| 4.59, then "re-entry".
    raw = _raw([(373.64, -83.1, -0.9), (373.74, -98.9, -2.75), (373.84, -98.8, -1.4),
                (374.17, -98.8, 4.59), (374.24, -95.65, 4.23), (374.31, -89.8, 2.2)])
    assert not EV._puck_seen_in_net(raw, 373.74, -89.0)


def test_slide_out_sideways_behind_net_rejected():
    # Condensed NYI@PIT t=486.4: y -2.8 -> +13 at x 93-96 never returns: behind the net, not in it.
    pts = [(485.87, 61.1, 0.2)] + [(486.40 + 0.0334 * k, 94.4 + 0.1 * k, -2.8 + 0.9 * k) for k in range(18)]
    assert not EV._puck_seen_in_net(_raw(pts), 486.40, 89.0)


def test_brief_off_mouth_glitch_kept():
    # NJD@TBL 6382635914112: y -11 for 0.06 s, back at y -1 by +0.5 s.
    raw = _raw([(41.17, 65.1, -1.3), (41.67, 97.3, -2.8), (41.78, 99.1, -3.5),
                (41.98, 98.0, -11.2), (42.04, 98.0, -11.1), (42.51, 99.3, -1.3)])
    assert EV._puck_seen_in_net(raw, 41.67, 89.0)


def test_puck_lifted_into_net_roof_kept():
    # OTT@FLA 6382633134112: in at (-89, -2.3); elevated in the net it projects deeper and toward -y
    # (camera on the +y side): (-91.3, -6.7) -> (-94, -10.8). Height, not a sideways exit.
    raw = _raw([(13.85, -86.3, -23.75), (14.25, -89.09, -2.3), (14.51, -88.54, -1.75), (14.81, -89.23, -3.54),
                (14.85, -91.28, -6.68), (15.02, -92.92, -9.19), (15.12, -94.07, -10.76), (15.35, -94.14, -10.35)])
    assert EV._puck_seen_in_net(raw, 14.25, -89.0)


def test_no_observed_puck_in_net_rejected():
    raw = _raw([(10.0, -80.0, 0.0), (10.5, -84.0, 1.0)])
    assert not EV._puck_seen_in_net(raw, 10.6, -89.0)


def test_cross_chunk_goal_dedupe():
    ev = pd.DataFrame([
        {"t": 27.8, "event": "GOAL", "team": "HOME"},
        {"t": 30.4, "event": "GOAL", "team": "HOME"},
        {"t": 29.0, "event": "SHOT_ATTEMPT", "team": "HOME"},
        {"t": 117.8, "event": "GOAL", "team": "AWAY"},
    ])
    out = FG.dedupe_goals(ev)
    assert list(out[out.event == "GOAL"].t) == [27.8, 117.8]
    assert (out.event == "SHOT_ATTEMPT").sum() == 1
