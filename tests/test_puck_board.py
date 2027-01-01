"""State-machine checks for board-aware tracking. Not a real-clip accuracy measurement."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "hockey_research"))

import puck_board as PB  # noqa: E402
import rink as R  # noqa: E402

HW = (720, 1280)


def _H():
    return np.linalg.inv(R.ptz_H_ft_to_img(0.0, 110.0, 38.0, 0.0, 0.0, 0.35, np.log(1800.0), HW))


def test_occlusion_gap_clears_predicted_coords_and_reacquires():
    H = _H()
    rows = []
    # Visible puck sliding toward the near boards, then a gap, then a direct reappearance.
    for i, y in enumerate((20.0, 28.0, 34.0)):
        rows.append({"frame": i * 2, "t": i * 2 / 60.0, "x_ft": 0.0, "y_ft": y, "px": 640.0, "py": 400.0,
                     "score": 0.9, "observed": True})
    rows.append({"frame": 10, "t": 10 / 60.0, "x_ft": 0.0, "y_ft": 40.0, "px": 640.0, "py": 450.0,
                 "score": 0.5, "observed": False})
    rows.append({"frame": 16, "t": 16 / 60.0, "x_ft": 2.0, "y_ft": 30.0, "px": 650.0, "py": 380.0,
                 "score": 0.8, "observed": True})
    pk = pd.DataFrame(rows)
    out, hyps = PB.annotate_board_track(pk, {f: H for f in pk.frame}, HW, fps=60.0)
    gap = out[out.frame == 10].iloc[0]
    assert gap.vis_state in (PB.NEAR, PB.FAR)
    assert not np.isfinite(gap.x_ft)
    assert bool(gap.observed) is False
    assert hyps and hyps[0]["hypotheses"]
    assert all(h["kind"] for h in hyps[0]["hypotheses"])
    assert out[out.frame == 16].iloc[0].vis_state == PB.REACQ
    assert out[out.frame == 0].iloc[0].vis_state == PB.DIRECT


def test_visible_far_board_coast_is_not_occlusion():
    H = _H()
    rows = [
        {"frame": 0, "t": 0.0, "x_ft": 10.0, "y_ft": -20.0, "score": 0.9, "observed": True},
        {"frame": 6, "t": 6 / 60.0, "x_ft": 11.0, "y_ft": -26.0, "score": 0.9, "observed": True},
        {"frame": 18, "t": 18 / 60.0, "x_ft": 12.0, "y_ft": -34.0, "score": 0.4, "observed": False},
    ]
    out, hyps = PB.annotate_board_track(pd.DataFrame(rows), {0: H, 6: H, 18: H}, HW, fps=60.0)
    # Camera on +Y sees the far boards; a gap there is a lost track, not hidden ice.
    assert out[out.frame == 18].iloc[0].vis_state == PB.LOST
    assert hyps == []


def test_belief_pixel_on_dasher_is_not_kept_as_ice():
    import rink_visibility as V

    H = _H()
    pose = V.recover_pose_from_homography(H, HW)
    uv = pose.project([[0.0, 42.5, 1.8]])[0]
    rows = [
        {"frame": 0, "t": 0.0, "x_ft": 0.0, "y_ft": 0.0, "px": 640.0, "py": 360.0, "score": 0.9, "observed": True},
        {"frame": 4, "t": 4 / 60.0, "x_ft": 0.0, "y_ft": 41.0, "px": float(uv[0]), "py": float(uv[1]),
         "score": 0.4, "observed": False},
    ]
    out, _ = PB.annotate_board_track(pd.DataFrame(rows), {0: H, 4: H}, HW, fps=60.0)
    gap = out[out.frame == 4].iloc[0]
    assert not np.isfinite(gap.x_ft)
    assert bool(gap.observed) is False


def test_visible_gap_is_not_called_board_occlusion():
    H = _H()
    rows = [
        {"frame": 0, "t": 0.0, "x_ft": 0.0, "y_ft": 0.0, "score": 0.9, "observed": True},
        {"frame": 4, "t": 4 / 60.0, "x_ft": 1.0, "y_ft": 0.5, "score": 0.4, "observed": False},
        {"frame": 8, "t": 8 / 60.0, "x_ft": 2.0, "y_ft": 1.0, "score": 0.9, "observed": True},
    ]
    out, hyps = PB.annotate_board_track(pd.DataFrame(rows), {0: H, 4: H, 8: H}, HW, fps=60.0)
    assert out[out.frame == 4].iloc[0].vis_state == PB.LOST
    assert np.isfinite(out[out.frame == 4].iloc[0].x_ft)
    assert hyps == []


def test_events_ignore_occluded_rows():
    import events as EV

    pk = pd.DataFrame([
        {"frame": 0, "t": 0.0, "x_ft": 0.0, "y_ft": 0.0, "score": 0.9, "observed": True, "vis_state": "DIRECTLY_OBSERVED"},
        {"frame": 2, "t": 0.03, "x_ft": np.nan, "y_ft": np.nan, "score": 0.4, "observed": False, "vis_state": "OCCLUDED_NEAR_BOARD"},
        {"frame": 4, "t": 0.07, "x_ft": 1.0, "y_ft": 0.5, "score": 0.9, "observed": True, "vis_state": "REACQUIRED"},
    ])
    pl = pd.DataFrame(columns=["frame", "team", "role_cid", "foot_x_ft", "foot_y_ft", "track_id"])
    ev = EV.detect_events(pl, pk)
    # No completed event may be minted from the blank occlusion row.
    assert ev is not None
    if len(ev):
        assert "puck_provenance" in ev.columns
        assert not ((ev["event"].isin(["PASS_COMPLETE", "SHOT_ATTEMPT", "TURNOVER"])) & (ev["t"] > 0.0) & (ev["t"] < 0.07)).any()
