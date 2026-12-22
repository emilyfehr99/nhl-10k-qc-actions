"""Puck on camera-far side of blade → inject puck-at-blade under possession."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "hockey_research"))
import render_modern as RM  # noqa: E402


def test_injects_puck_at_blade_during_blackout():
    # Identity-ish H: image px ~= feet scaled (toy)
    H = np.array([[0.15, 0.0, -96.0], [0.0, 0.12, -42.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    # Strong puck at f=0 near skater; blackout f=2,4; return f=6
    pk = pd.DataFrame([
        {"frame": 0, "t": 0.0, "px": 640.0, "py": 400.0, "x_ft": 10.0, "y_ft": 5.0, "score": 0.8},
        {"frame": 6, "t": 0.1, "px": 650.0, "py": 410.0, "x_ft": 12.0, "y_ft": 5.5, "score": 0.75},
    ])
    pl = pd.DataFrame([
        {"frame": f, "t": f / 60.0, "track_id": 1, "team": "HOME", "role_cid": 4,
         "foot_x_ft": 10.5 + 0.3 * f, "foot_y_ft": 5.2}
        for f in (0, 2, 4, 6)
    ])
    # Blade ice contact near coast (H maps px≈(x+96)/0.15, py≈(y+42)/0.12)
    # coast≈(10.7,5.2) → px≈711, py≈394 → box_n around that
    sticks = {
        2: [{"kind": "blade", "team": "HOME", "score": 0.7,
             "box_n": [0.54, 0.52, 0.58, 0.58]}],
        4: [{"kind": "blade", "team": "HOME", "score": 0.65,
             "box_n": [0.55, 0.52, 0.59, 0.58]}],
    }
    Hmap = {f: H.copy() for f in (0, 2, 4, 6)}
    out = RM.refine_puck_with_blade_occlusion(
        pk, sticks, Hmap, players_df=pl, frame_wh=(1280, 720), fps=60.0,
    )
    frames = set(out["frame"].astype(int))
    assert 2 in frames or 4 in frames, f"blade blackout not filled: {sorted(frames)}"


def test_board_corridor_blackout_fills_linear_coast():
    """CHI@FLA @~8s: YOLO dark on near boards; fill coast between strong endpoints."""
    H = np.eye(3, dtype=np.float64)
    pk = pd.DataFrame([
        {"frame": 0, "t": 0.0, "px": 100.0, "py": 100.0, "x_ft": -33.0, "y_ft": 22.0, "score": 0.9},
        {"frame": 60, "t": 1.0, "px": 200.0, "py": 200.0, "x_ft": -76.0, "y_ft": 4.0, "score": 0.7},
    ])
    Hmap = {f: H.copy() for f in range(0, 61, 2)}
    sticks = {f: [] for f in Hmap}
    out = RM.refine_puck_with_blade_occlusion(
        pk, sticks, Hmap, frame_wh=(1280, 720), fps=60.0,
    )
    mid = out[(out["frame"] > 0) & (out["frame"] < 60)]
    assert len(mid) >= 3, f"board coast not filled: {out['frame'].tolist()}"


if __name__ == "__main__":
    test_injects_puck_at_blade_during_blackout()
    print("ok")
