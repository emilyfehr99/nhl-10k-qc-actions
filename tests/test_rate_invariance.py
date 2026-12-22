"""Coarse player sampling must not starve event logic of players at puck frames.

detect_events looks players up at the puck's exact frame; with players at 10fps and
the puck at 30fps that lookup returned nobody on 2/3 of puck frames (halving player
rate alone dropped 3/3 zone entries and ~half the passes on the QC caches).
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "hockey_research"))
import events as EV  # noqa: E402


def _players(frames, tid=1, x0=0.0, vx=30.0):
    return pd.DataFrame([
        {"frame": f, "t": f / 60.0, "track_id": tid, "role_cid": 4, "team": "HOME",
         "foot_x_ft": x0 + vx * f / 60.0, "foot_y_ft": 0.0, "bridged": 0}
        for f in frames
    ])


def test_densify_fills_puck_frames_linearly():
    pl = _players(range(0, 61, 6))  # 10fps
    puck_ft = {f: f / 60.0 for f in range(0, 61, 2)}  # 30fps
    out = EV._densify_players(pl, puck_ft)
    assert set(puck_ft) <= set(out["frame"].astype(int))
    r = out[out["frame"] == 2].iloc[0]
    assert abs(r["foot_x_ft"] - 1.0) < 1e-6 and abs(r["t"] - 2 / 60.0) < 1e-9
    assert int(r["bridged"]) == 1
    assert int(out[out["frame"] == 6].iloc[0]["bridged"]) == 0


def test_densify_respects_gap_limit():
    pl = _players([0, 60])  # 1.0s gap > 0.35s
    out = EV._densify_players(pl, {30: 0.5})
    assert 30 not in set(out["frame"].astype(int))


def test_densify_noop_when_frames_present():
    pl = _players(range(0, 31, 2))
    out = EV._densify_players(pl, {f: f / 60.0 for f in range(0, 31, 2)})
    assert len(out) == len(pl)
