"""Isolated mechanisms confirmed during the missed-goal diagnosis.

These tests do not set detector thresholds and do not require a goal to be emitted.
They check that an interpolated Viterbi row is not treated as a direct observation.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "hockey_research"))

import events as EV  # noqa: E402
import puck_belief as PB  # noqa: E402
import render_modern as RM  # noqa: E402


def _belief_row(frame: int, score: float = 0.60) -> dict:
    return {
        "frame": frame,
        "t": frame / 60.0,
        "x_ft": 80.0,
        "y_ft": 1.0,
        "px": 700.0,
        "py": 400.0,
        "score": score,
        "puck_mode": "LOOSE_SLIDE",
        "sigma": 2.0,
        "owner_tid": -1,
        "owner_team": "",
        "observed": False,
    }


def test_viterbi_bridge_scores_are_not_direct_observations():
    """track_puck_viterbi writes gap fills at exactly 0.45, 0.50, or 0.55.

    merge_belief_with_detections currently copies any pk_det row with score >= 0.42
    and sets observed=True. An interpolated row is not a detection, so it must stay
    unobserved. This is the mechanism measured on PIT f636-f656 and COL f600/f640.
    """
    belief = pd.DataFrame([_belief_row(10), _belief_row(12), _belief_row(14)])
    bridges = pd.DataFrame([
        {"frame": 10, "t": 10 / 60.0, "x_ft": 81.0, "y_ft": 1.2, "px": 702.0, "py": 401.0, "score": 0.45},
        {"frame": 12, "t": 12 / 60.0, "x_ft": 82.0, "y_ft": 1.3, "px": 704.0, "py": 402.0, "score": 0.50},
        {"frame": 14, "t": 14 / 60.0, "x_ft": 83.0, "y_ft": 1.4, "px": 706.0, "py": 403.0, "score": 0.55},
    ])
    out = PB.merge_belief_with_detections(bridges, belief)
    assert list(out["observed"].astype(bool)) == [False, False, False]


def test_raw_observed_ignores_unobserved_bridge_rows():
    """Goal confirmation reads _raw_observed, which keeps observed rows with score >= 0.12."""
    belief = pd.DataFrame([_belief_row(10)])
    bridge = pd.DataFrame([
        {"frame": 10, "t": 10 / 60.0, "x_ft": 94.0, "y_ft": 0.2, "px": 900.0, "py": 300.0, "score": 0.50},
    ])
    merged = PB.merge_belief_with_detections(bridge, belief)
    xs, ys, ts = EV._raw_observed(merged)
    assert len(xs) == 0


def test_real_detection_score_remains_an_observation():
    belief = pd.DataFrame([_belief_row(2)])
    det = pd.DataFrame([
        {"frame": 2, "t": 2 / 60.0, "x_ft": 70.0, "y_ft": -2.0, "px": 640.0, "py": 360.0, "score": 0.80},
    ])
    out = PB.merge_belief_with_detections(det, belief)
    row = out[out["frame"] == 2].iloc[0]
    assert bool(row["observed"]) is True
    assert abs(float(row["x_ft"]) - 70.0) < 1e-6


def test_viterbi_gap_fill_is_marked_unobserved():
    """A linear bridge between two detections is an inferred position."""
    import numpy as np

    H = np.eye(3, dtype=np.float64)
    cands = pd.DataFrame([
        {"frame": 0, "px": 10.0, "py": 10.0, "x_ft": 0.0, "y_ft": 0.0, "score": 0.90, "unary": 1.4},
        {"frame": 8, "px": 18.0, "py": 10.0, "x_ft": 8.0, "y_ft": 0.0, "score": 0.88, "unary": 1.4},
    ])
    out = RM.track_puck_viterbi(cands, [0, 2, 4, 6, 8], {f: H for f in (0, 2, 4, 6, 8)}, fps=60.0)
    bridges = out[out["source"] == "bridge"]
    dets = out[out["source"] == "detection"]
    assert len(dets) == 2
    assert bool(dets["observed"].all())
    assert len(bridges) >= 1
    assert not bool(bridges["observed"].any())
    merged = PB.merge_belief_with_detections(
        out,
        pd.DataFrame([_belief_row(int(f)) for f in out["frame"]]),
    )
    assert not bool(merged.loc[merged["source"] != "detection", "observed"].any())


def test_belief_does_not_treat_bridge_as_observation():
    import numpy as np

    H = np.eye(3, dtype=np.float64)
    pk = pd.DataFrame([
        {"frame": 0, "t": 0.0, "px": 100.0, "py": 100.0, "x_ft": 0.0, "y_ft": 0.0, "score": 0.90, "observed": True, "source": "detection"},
        {"frame": 2, "t": 2 / 60.0, "px": 110.0, "py": 100.0, "x_ft": 4.0, "y_ft": 0.0, "score": 0.50, "observed": False, "source": "bridge"},
        {"frame": 4, "t": 4 / 60.0, "px": 120.0, "py": 100.0, "x_ft": 8.0, "y_ft": 0.0, "score": 0.88, "observed": True, "source": "detection"},
    ])
    out = PB.run_puck_belief(pk, None, {}, {0: H, 2: H, 4: H}, (1280, 720), 60.0)
    mid = out[out["frame"] == 2].iloc[0]
    assert bool(mid["observed"]) is False


def test_subgate_hit_does_not_block_in_net_remeasure():
    """ANA@SJS 6382641432112 f812: the in-net puck scored 0.143.

    HockeyAI at the live 640 size missed it. The first anchor is f816. The
    weak hit must not block a body measurement on f812, and that body maps
    inside the mouth.
    """
    from pathlib import Path
    import cv2
    import numpy as np
    import pytest
    import render_nhl_broadcast as RNB

    video = Path("/tmp/qc0/ANA_at_SJS_6382641432112/source.mp4")
    if not video.is_file():
        pytest.skip("ANA QC clip is not on this machine")
    frames = [812, 814, 816, 818]
    cap = cv2.VideoCapture(str(video))
    grays = []
    for frame in frames:
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame)
        ok, image = cap.read()
        assert ok
        grays.append(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY))
    cap.release()
    boxes = {i: np.zeros((0, 4)) for i in range(len(frames))}
    cands = [
        {"frame": 812, "px": 340.27, "py": 245.23, "x_ft": -91.33, "y_ft": -3.96,
         "score": 0.143, "unary": 0.985, "source": "detection"},
        {"frame": 816, "px": 357.0, "py": 244.0, "x_ft": -91.40, "y_ft": -4.55,
         "score": 0.429, "unary": 1.4, "source": "detection"},
        {"frame": 818, "px": 361.0, "py": 243.2, "x_ft": -91.53, "y_ft": -4.65,
         "score": 0.577, "unary": 1.6, "source": "detection"},
    ]
    out = RNB._recover_missed_puck_bodies(
        cands, list(range(len(frames))), frames, grays, boxes, {}, {}, grays[0].shape,
    )
    hit = [row for row in out if int(row["frame"]) == 812]
    assert len(hit) == 1
    assert hit[0]["source"] == "body_remeasure"
    assert float(hit[0]["score"]) >= 0.28
    assert abs(float(hit[0]["px"]) - 340.0) < 6.0
    assert abs(float(hit[0]["py"]) - 245.0) < 6.0


def test_body_remeasure_stays_a_current_frame_observation():
    belief = pd.DataFrame([_belief_row(2)])
    det = pd.DataFrame([
        {"frame": 2, "t": 2 / 60.0, "x_ft": 70.0, "y_ft": -2.0, "px": 640.0, "py": 360.0,
         "score": 0.46, "observed": True, "source": "body_remeasure"},
    ])
    assert PB.is_direct_observation(det.iloc[0]) is True
    out = PB.merge_belief_with_detections(det, belief)
    row = out[out["frame"] == 2].iloc[0]
    assert bool(row["observed"]) is True
    assert str(row["source"]) == "body_remeasure"
    assert abs(float(row["px"]) - 640.0) < 1e-6


def test_replay_goal_belongs_to_the_team_attacking_the_crease_goalie():
    """PIT f2084: the crease goalie is HOME. A skater vote does not name the scorer."""
    import numpy as np
    import render_nhl_broadcast as RNB

    home_c = np.array([121.0, 140.0, 120.0])
    away_c = np.array([341.0, 132.0, 120.0])
    l_mid = 0.5 * (float(home_c[0]) + float(away_c[0])) / 2.2
    amb = 20.0
    players = [
        {"role_cid": 3, "foot_x_px": 569.0, "foot_y_px": 339.0, "L": 45.0, "a": 140.0, "b_lab": 104.0},
        {"role_cid": 4, "foot_x_px": 807.0, "foot_y_px": 366.0, "L": 54.0, "a": 140.0, "b_lab": 121.0},
        {"role_cid": 4, "foot_x_px": 455.0, "foot_y_px": 327.0, "L": 144.0, "a": 134.0, "b_lab": 125.0},
        {"role_cid": 4, "foot_x_px": 888.0, "foot_y_px": 407.0, "L": 177.0, "a": 135.0, "b_lab": 113.0},
    ]
    team = RNB._net_region_scoring_team(players, 652.0, 263.0, home_c, away_c, l_mid, amb, 0.21 * 1280)
    assert team == "AWAY"


def test_replay_goal_is_withheld_without_a_crease_goalie():
    import numpy as np
    import render_nhl_broadcast as RNB

    home_c = np.array([121.0, 140.0, 120.0])
    away_c = np.array([341.0, 132.0, 120.0])
    l_mid = 0.5 * (float(home_c[0]) + float(away_c[0])) / 2.2
    players = [
        {"role_cid": 4, "foot_x_px": 807.0, "foot_y_px": 366.0, "L": 54.0, "a": 140.0, "b_lab": 121.0},
    ]
    assert RNB._net_region_scoring_team(players, 652.0, 263.0, home_c, away_c, l_mid, 20.0, 0.21 * 1280) is None


def test_weak_detection_below_existing_gate_is_not_an_observation():
    """Provenance does not lower the existing 0.28 observation floor."""
    belief = pd.DataFrame([_belief_row(2)])
    det = pd.DataFrame([
        {"frame": 2, "t": 2 / 60.0, "x_ft": 70.0, "y_ft": -2.0, "px": 640.0, "py": 360.0,
         "score": 0.13, "observed": True, "source": "detection"},
    ])
    assert PB.is_direct_observation(det.iloc[0]) is False
    out = PB.merge_belief_with_detections(det, belief)
    row = out[out["frame"] == 2].iloc[0]
    assert bool(row["observed"]) is False
