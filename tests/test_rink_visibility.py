"""Geometry checks for the board visibility model.

These tests verify the model is internally consistent with the camera and the NHL board
dimensions. They are not a measurement of real-broadcast accuracy.
"""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "hockey_research"))

import rink as R  # noqa: E402
import rink_visibility as V  # noqa: E402

HW = (720, 1280)


def _pose(Yc, Zc, pan=0.0, tilt=0.35, f=1600.0):
    return V.pose_from_ptz((0.0, Yc, Zc, 0.0), pan, tilt, np.log(f), HW, R)


def test_unknown_without_pose():
    assert V.classify_puck(None, 0.0, 40.0)["visibility"] == V.UNKNOWN


def test_near_board_shadow_depends_on_camera_height():
    low, high = _pose(95.0, 18.0, tilt=0.25), _pose(95.0, 55.0, tilt=0.45)
    # Same ice point, 2.5 ft inside the near boards: hidden from the low camera, visible from the high one
    # only if the camera clears the 3.5 ft dasher. y=39 is inside the low-camera shadow and outside the high one.
    assert V.classify_puck(low, 0.0, 39.0)["visibility"] == V.FULL
    assert V.classify_puck(high, 0.0, 36.0)["visibility"] == V.VISIBLE
    # Centre ice stays visible from both: the near boundary is not a permanent blind zone.
    assert V.classify_puck(low, 0.0, 0.0)["visibility"] == V.VISIBLE
    assert V.classify_puck(high, 0.0, 0.0)["visibility"] == V.VISIBLE


def test_far_boards_do_not_hide_ice_in_front_of_them():
    pose = _pose(110.0, 38.0)
    assert V.classify_puck(pose, 0.0, -40.0)["visibility"] == V.VISIBLE
    assert V.classify_puck(pose, 20.0, -41.0)["visibility"] == V.VISIBLE


def test_camera_side_defines_near_boards():
    # Camera on the -Y side: the -Y boards are the near boards.
    pose = V.pose_from_ptz((0.0, -110.0, 38.0, 0.0), np.pi, 0.35, np.log(1800.0), HW, R)
    assert V.classify_puck(pose, 0.0, -40.0)["visibility"] == V.FULL
    assert V.classify_puck(pose, 0.0, 40.0)["visibility"] == V.VISIBLE


def test_glass_is_transparent():
    # A ray that clears the dasher but passes through side glass still sees centre ice.
    pose = _pose(110.0, 38.0)
    assert V.classify_point(pose, (0.0, 0.0, 0.04)) == V.VISIBLE


def test_pose_recovery_matches_ptz_camera():
    H = np.linalg.inv(R.ptz_H_ft_to_img(0.0, 110.0, 38.0, 0.0, 0.0, 0.35, np.log(1800.0), HW))
    pose = V.recover_pose_from_homography(H, HW)
    assert pose is not None and pose.source == "homography_zhang"
    assert abs(pose.C[1] - 110.0) < 4.0 and abs(pose.C[2] - 38.0) < 3.0
    assert "principal_point_at_centre" in pose.assumptions
    # Recovered pose must look at the ice and reproject it, not only recover a camera centre.
    uv = pose.project([[0.0, 0.0, 0.0], [20.0, 10.0, 0.0]])
    Hi = np.linalg.inv(H)
    for p, got in zip(((0.0, 0.0), (20.0, 10.0)), uv):
        q = Hi @ np.array([p[0], p[1], 1.0])
        q = q[:2] / q[2]
        assert np.linalg.norm(got - q) < 2.0
    hit = V.first_surface(pose, (float(uv[0][0]), float(uv[0][1])))
    assert hit["surface"] == "ice"


def test_calib_record_marks_cuts_and_invalid_frames():
    from hockey_research.render_nhl_broadcast import _calib_frame_records

    H = np.linalg.inv(R.ptz_H_ft_to_img(0.0, 110.0, 38.0, 0.0, 0.0, 0.35, np.log(1800.0), HW))
    f_idx = [0, 2, 4, 6]
    shots = [(0, 2), (2, 4)]
    H_map = {0: H, 2: H, 4: None, 6: H}
    rec = _calib_frame_records(f_idx, shots, H_map, {0: 0.3, 2: 0.4, 6: 1.1},
                               {0: "ba_ptz", 2: "feature_fb", 6: "seed_flow"}, {}, HW)
    assert rec["0"]["valid"] and rec["0"]["pose_source"] == "homography_zhang"
    assert rec["4"]["valid"] is False and rec["4"]["confidence"] == 0.0
    assert rec["4"]["cut"] is True  # frame 4 starts the second shot
    assert rec["0"]["cut"] is False


def test_pixel_on_near_dasher_is_not_ice():
    pose = _pose(110.0, 38.0)
    # Project a point on the near dasher face, halfway up the board.
    uv = pose.project([[0.0, 42.5, 1.8]])[0]
    assert np.isfinite(uv).all()
    hit = V.first_surface(pose, (float(uv[0]), float(uv[1])))
    assert hit["surface"] == "dasher"


def test_ray_through_near_glass_still_reaches_visible_ice():
    pose = _pose(110.0, 38.0)
    uv = pose.project([[0.0, 20.0, 0.0]])[0]
    hit = V.first_surface(pose, (float(uv[0]), float(uv[1])))
    assert hit["surface"] == "ice"
    assert abs(hit["xyz"][1] - 20.0) < 0.4
