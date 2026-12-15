"""Regression: linear Viterbi coasts must not survive sanitize (CHI@FLA clip3)."""
from __future__ import annotations

import math
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "hockey_research"))
import events as EV  # noqa: E402


def _synthetic_board_coast() -> pd.DataFrame:
    """Constant-step score=0.50 bridge drifting toward boards (clip3 failure mode)."""
    rows = []
    x, y = -73.4, -2.27
    t0 = 10.043
    for i in range(24):
        rows.append({
            "frame": 600 + 2 * i,
            "t": t0 + i / 30.0,
            "x_ft": x + i * 0.015,
            "y_ft": y + i * (-0.925),
            "score": 0.50,
        })
    return pd.DataFrame(rows)


def test_linear_synthetic_coast_dropped():
    pk = _synthetic_board_coast()
    out = EV.sanitize_puck_tracks(pk, players=None)
    # Entire coast run should be removed (may keep <3 → empty)
    assert len(out) < 8, f"coast survived: {len(out)} rows"
    if len(out):
        span = abs(float(out["y_ft"].iloc[-1]) - float(out["y_ft"].iloc[0]))
        assert span < 5.0, f"board drift remained span={span}"


def test_real_motion_kept():
    """A real ~55mph rush toward the net must not be wiped by the coast killer."""
    rows = []
    x, y = -55.0, 2.0
    t0 = 9.0
    for i in range(12):
        # ~2.7 ft/frame @ 30fps ≈ 55 mph toward -89
        rows.append({
            "frame": 100 + 2 * i,
            "t": t0 + i / 30.0,
            "x_ft": x - i * 2.7,
            "y_ft": y - i * 0.15,
            "score": 0.72 + (i % 3) * 0.05,
        })
    out = EV.sanitize_puck_tracks(pd.DataFrame(rows), players=None)
    assert len(out) >= 8
    assert float(out["x_ft"].iloc[-1]) < float(out["x_ft"].iloc[0])


def test_diagonal_rigid_coast_dropped():
    """Clip2 failure: constant dx,dy @ score=0.50 crossing blue (both axes move)."""
    rows = []
    x, y = 43.5, 14.5
    t0 = 0.4
    for i in range(14):
        rows.append({
            "frame": 24 + 2 * i,
            "t": t0 + i / 30.0,
            "x_ft": x - i * 1.695,
            "y_ft": y + i * 0.655,
            "score": 0.50,
        })
    out = EV.sanitize_puck_tracks(pd.DataFrame(rows), players=None)
    assert len(out) < 8, f"diagonal coast survived: {len(out)}"


if __name__ == "__main__":
    test_linear_synthetic_coast_dropped()
    test_real_motion_kept()
    test_diagonal_rigid_coast_dropped()
    print("ok")

