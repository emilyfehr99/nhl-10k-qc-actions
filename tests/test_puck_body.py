"""A puck observation must sit on a visible puck body in the same frame."""
from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "hockey_research"))

import puck_body as PB  # noqa: E402

CLIPS = {
    "CHI": Path("/tmp/baseline_clips/CHI_at_FLA_6382220522112.mp4"),
    "PIT": Path("/tmp/baseline_clips/PIT_at_NYR_6382231956112.mp4"),
    "COL": Path("/tmp/baseline_clips/COL_at_LAK_6382242169112.mp4"),
    "MTL": Path("/tmp/baseline_clips/MTL_at_TOR_6382393991112.mp4"),
    "CGY": Path("/tmp/baseline_clips/CGY_at_EDM_6382428491112.mp4"),
    "NJD": Path("/tmp/baseline_clips/NJD_at_CAR_6382532775112.mp4"),
}
TRACKS = {
    "CHI": ROOT / "qc_runs/puck_track_new/6382220522112/pucks.csv",
    "PIT": ROOT / "qc_runs/puck_track_new/6382231956112/pucks.csv",
    "COL": ROOT / "qc_runs/puck_track_new/6382242169112/pucks.csv",
    "MTL": ROOT / "qc_runs/puck_track_new/6382393991112/pucks.csv",
    "CGY": ROOT / "qc_runs/puck_track_new/6382428491112/pucks.csv",
    "NJD": ROOT / "qc_runs/puck_track_new/6382532775112/pucks.csv",
}


def _gray(clip: str, frame: int) -> np.ndarray:
    path = CLIPS[clip]
    if not path.is_file():
        pytest.skip(f"missing clip {path}")
    cap = cv2.VideoCapture(str(path))
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame)
    ok, image = cap.read()
    cap.release()
    assert ok
    return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)


def _mark(clip: str, frame: int) -> tuple[float, float]:
    import pandas as pd

    path = TRACKS[clip]
    if not path.is_file():
        pytest.skip(f"missing track {path}")
    rows = pd.read_csv(path)
    row = rows[rows.frame == frame].iloc[0]
    return float(row.px), float(row.py)


def test_airborne_puck_stays_on_the_puck():
    gray = _gray("PIT", 494)
    u, v = _mark("PIT", 494)
    body = PB.localize_observation(gray, u, v)
    assert body is not None
    assert float(np.hypot(body["u"] - u, body["v"] - v)) <= 4.0
    assert body["contrast"] >= 160.0


def test_faint_puck_is_not_moved_onto_the_blade():
    gray = _gray("NJD", 372)
    u, v = _mark("NJD", 372)
    body = PB.localize_observation(gray, u, v)
    assert body is not None
    assert float(np.hypot(body["u"] - u, body["v"] - v)) <= 4.0


def test_stick_blade_is_not_a_puck_observation():
    gray = _gray("NJD", 468)
    u, v = _mark("NJD", 468)
    assert PB.localize_observation(gray, u, v) is None


def test_board_letter_is_not_a_puck_observation():
    gray = _gray("COL", 350)
    u, v = _mark("COL", 350)
    assert PB.localize_observation(gray, u, v) is None


def test_stick_on_ice_is_not_a_puck_observation():
    gray = _gray("CGY", 252)
    u, v = _mark("CGY", 252)
    assert PB.localize_observation(gray, u, v) is None


def test_gray_puck_is_not_moved_onto_the_blade():
    gray = _gray("CGY", 556)
    u, v = _mark("CGY", 556)
    body = PB.localize_observation(gray, u, v)
    assert body is not None
    assert float(np.hypot(body["u"] - u, body["v"] - v)) <= 4.0


def test_offset_peak_snaps_to_the_visible_puck():
    gray = _gray("CHI", 432)
    u, v = _mark("CHI", 432)
    body = PB.localize_observation(gray, u, v)
    assert body is not None
    assert abs(body["u"] - 412.5) <= 3.0
    assert abs(body["v"] - 481.8) <= 3.0


def test_faint_motion_puck_stays_an_observation():
    gray = _gray("MTL", 456)
    u, v = _mark("MTL", 456)
    body = PB.localize_observation(gray, u, v)
    assert body is not None
    assert float(np.hypot(body["u"] - u, body["v"] - v)) <= 6.0


def test_slot_puck_is_not_moved_onto_the_goalie_pad():
    gray = _gray("CGY", 178)
    u, v = _mark("CGY", 178)
    body = PB.localize_observation(gray, u, v)
    assert body is not None
    assert float(np.hypot(body["u"] - u, body["v"] - v)) <= 4.0


def test_net_peak_snaps_to_the_puck_in_the_net():
    gray = _gray("PIT", 536)
    u, v = _mark("PIT", 536)
    body = PB.localize_observation(gray, u, v)
    assert body is not None
    assert abs(body["u"] - 819.7) <= 3.0
    assert abs(body["v"] - 252.4) <= 3.0


def test_stick_blade_tip_on_a_shaft_is_not_a_puck():
    gray = _gray("MTL", 398)
    u, v = _mark("MTL", 398)
    assert PB.localize_observation(gray, u, v) is None


def test_slot_puck_stays_when_a_blade_is_nearby():
    gray = _gray("MTL", 430)
    u, v = _mark("MTL", 430)
    body = PB.localize_observation(gray, u, v)
    assert body is not None
    assert float(np.hypot(body["u"] - u, body["v"] - v)) <= 6.0
    assert PB.localize_observation(gray, 952.5, 510.1) is None


def test_blade_snap_onto_ice_is_not_a_puck():
    gray = _gray("NJD", 280)
    u, v = _mark("NJD", 280)
    body = PB.localize_observation(gray, u, v)
    assert body is not None
    assert float(np.hypot(body["u"] - 862.0, body["v"] - 347.0)) <= 4.0
    assert PB.localize_observation(gray, 1073.2, 374.8) is None


def test_lookback_remeasures_the_missed_chi_puck():
    gray_prev = _gray("CHI", 186)
    gray_miss = _gray("CHI", 188)
    prev = PB.localize_observation(gray_prev, 235.5, 431.1)
    assert prev is not None
    body = PB.remeasure_predicted_puck(gray_miss, prev["u"], prev["v"])
    assert body is not None
    assert abs(body["u"] - 223.9) <= 3.0
    assert abs(body["v"] - 432.1) <= 3.0


def test_lookback_remeasures_the_chi_puck_leaving_the_logo():
    chi = _gray("CHI", 414)
    body = PB.remeasure_predicted_puck(chi, 616.0, 481.5)
    assert body is not None
    assert abs(body["u"] - 616.0) <= 3.0
    assert abs(body["v"] - 481.5) <= 3.0
    chi_next = _gray("CHI", 418)
    body = PB.remeasure_predicted_puck(chi_next, 567.5, 482.5)
    assert body is not None
    assert abs(body["u"] - 567.5) <= 3.0
    assert abs(body["v"] - 482.5) <= 3.0


def test_lookback_keeps_the_puck_and_drops_the_darker_neighbor():
    mtl = _gray("MTL", 438)
    body = PB.remeasure_predicted_puck(mtl, 869.7, 421.8)
    assert body is not None
    assert abs(body["u"] - 869.0) <= 3.0
    assert abs(body["v"] - 422.0) <= 3.0
    mtl_skate = _gray("MTL", 264)
    body = PB.remeasure_predicted_puck(mtl_skate, 821.0, 389.0)
    assert body is not None
    assert abs(body["u"] - 829.0) <= 3.0
    assert abs(body["v"] - 387.5) <= 3.0
    col = _gray("COL", 182)
    body = PB.remeasure_predicted_puck(col, 1049.57, 383.59)
    assert body is not None
    assert abs(body["u"] - 1052.1) <= 3.0
    assert abs(body["v"] - 387.1) <= 3.0


def test_lookback_rejects_a_stick_and_a_helmet():
    chi = _gray("CHI", 522)
    assert PB.localize_observation(chi, 452.1, 501.1) is not None
    assert PB.remeasure_predicted_puck(chi, 452.1, 501.1) is None
    pit = _gray("PIT", 534)
    assert PB.localize_observation(pit, 815.8, 250.2) is not None
    assert PB.remeasure_predicted_puck(pit, 815.8, 250.2) is None


def test_lookback_remeasures_the_chi_close_up_puck():
    gray = _gray("CHI", 630)
    body = PB.remeasure_predicted_puck(gray, 412.6, 399.7)
    assert body is not None
    assert abs(body["u"] - 412.6) <= 4.0
    assert abs(body["v"] - 399.7) <= 4.0


def test_lookback_rejects_helmet_jersey_skate_and_smears():
    cgy_helmet = _gray("CGY", 236)
    assert PB.remeasure_predicted_puck(cgy_helmet, 789.3, 582.2) is None
    njd_jersey = _gray("NJD", 2660)
    assert PB.remeasure_predicted_puck(njd_jersey, 1037.8, 292.2) is None
    njd_skate = _gray("NJD", 2680)
    assert PB.remeasure_predicted_puck(njd_skate, 1124.7, 313.5) is None
    col_board = _gray("COL", 364)
    assert PB.remeasure_predicted_puck(col_board, 595.5, 612.4) is None
    col_smear = _gray("COL", 570)
    assert PB.remeasure_predicted_puck(col_smear, 381.0, 336.5) is None
    cgy_smear = _gray("CGY", 828)
    assert PB.remeasure_predicted_puck(cgy_smear, 486.9, 429.7) is None
    cgy_shadow = _gray("CGY", 554)
    assert PB.remeasure_predicted_puck(cgy_shadow, 914.0, 554.8) is None


def test_lookback_does_not_invent_a_puck_on_the_cgy_board_frame():
    gray_prev = _gray("CGY", 6)
    gray_miss = _gray("CGY", 8)
    prev = PB.localize_observation(gray_prev, 301.4, 629.3)
    assert prev is not None
    assert PB.remeasure_predicted_puck(gray_miss, prev["u"], prev["v"]) is None


def test_blade_reject_uses_measured_run_and_fill():
    body = {"run": 19, "fill": 0.43, "side": 7, "contrast": 195.0, "area": 18}
    assert PB._rejected_body(body) is True
    close_puck = {"run": 17, "fill": 0.44, "side": 11, "contrast": 211.0, "area": 39}
    assert PB._rejected_body(close_puck) is False
