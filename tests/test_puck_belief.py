"""Continuous Puck Belief — physics fill through YOLO blackouts."""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "hockey_research"))

import puck_belief as PB  # noqa: E402


def test_board_blackout_keeps_continuous_track():
    """CHI@FLA @~8s pattern: strong dets, 0.9s hole along boards, reappear."""
    H = np.eye(3, dtype=np.float64)
    rows = []
    # Approach along boards
    for i, x in enumerate(np.linspace(-50, -33, 8)):
        f = i * 2
        rows.append({
            "frame": f, "t": f / 60.0, "px": 100.0 + i, "py": 500.0,
            "x_ft": float(x), "y_ft": 28.0 - 0.3 * i, "score": 0.9,
        })
    # Reappear deeper OZ after ~0.9s gap (54 frames @60fps)
    rows.append({
        "frame": 70, "t": 70 / 60.0, "px": 200.0, "py": 400.0,
        "x_ft": -72.0, "y_ft": 8.0, "score": 0.75,
    })
    pk = pd.DataFrame(rows)
    # Skater owner near start
    pl_rows = []
    for f in list(range(0, 16, 2)) + list(range(16, 71, 2)):
        pl_rows.append({
            "frame": f, "t": f / 60.0, "track_id": 7, "team": "AWAY", "role_cid": 4,
            "foot_x_ft": -48.0 - 0.2 * (f / 2), "foot_y_ft": 30.0,
        })
        pl_rows.append({
            "frame": f, "t": f / 60.0, "track_id": 19, "team": "AWAY", "role_cid": 4,
            "foot_x_ft": -60.0 - 0.15 * (f / 2), "foot_y_ft": 22.0,
        })
    pl = pd.DataFrame(pl_rows)
    Hmap = {f: H.copy() for f in range(0, 72, 2)}
    out = PB.run_puck_belief(
        pk, players_df=pl, sticks_by_frame={}, H_i2f_map=Hmap,
        frame_wh=(1280, 720), fps=60.0,
        attack_gx={"HOME": 89.0, "AWAY": -89.0},
    )
    gap = out[(out["frame"] > 14) & (out["frame"] < 70)]
    assert len(gap) >= 8, f"board blackout not filled: n={len(gap)}"
    # Path should stay continuous (no teleport mid-gap)
    xs = gap["x_ft"].to_numpy()
    assert np.max(np.abs(np.diff(xs))) < 12.0
    assert "puck_mode" in out.columns


def test_on_stick_snaps_to_blade():
    H = np.array([[0.15, 0.0, -96.0], [0.0, 0.12, -42.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    pk = pd.DataFrame([
        {"frame": 0, "t": 0.0, "px": 640.0, "py": 400.0, "x_ft": 10.0, "y_ft": 5.0, "score": 0.85},
        {"frame": 10, "t": 10 / 60.0, "px": 650.0, "py": 410.0, "x_ft": 12.0, "y_ft": 5.5, "score": 0.8},
    ])
    pl = pd.DataFrame([
        {"frame": f, "t": f / 60.0, "track_id": 1, "team": "HOME", "role_cid": 4,
         "foot_x_ft": 10.5, "foot_y_ft": 5.0}
        for f in range(0, 12, 2)
    ])
    # Blade near coast during dark frames
    sticks = {
        f: [{"kind": "blade", "team": "HOME", "score": 0.7,
             "box_n": [0.54, 0.52, 0.58, 0.58]}]
        for f in (2, 4, 6, 8)
    }
    Hmap = {f: H.copy() for f in range(0, 12, 2)}
    out = PB.run_puck_belief(pk, pl, sticks, Hmap, (1280, 720), 60.0)
    mid = out[(out["frame"] >= 2) & (out["frame"] <= 8)]
    assert len(mid) >= 1
    assert (mid["score"] >= 0.55).any() or (mid["puck_mode"] == "ON_STICK").any()


def test_merge_prefers_strong_detections():
    belief = pd.DataFrame([
        {"frame": 0, "t": 0.0, "x_ft": 1.0, "y_ft": 1.0, "px": 0, "py": 0,
         "score": 0.60, "puck_mode": "LOOSE_SLIDE", "sigma": 2.0,
         "owner_tid": -1, "owner_team": "", "observed": False},
        {"frame": 2, "t": 0.04, "x_ft": 2.0, "y_ft": 1.0, "px": 0, "py": 0,
         "score": 0.60, "puck_mode": "LOOSE_SLIDE", "sigma": 2.0,
         "owner_tid": -1, "owner_team": "", "observed": False},
    ])
    det = pd.DataFrame([
        {"frame": 2, "t": 0.04, "x_ft": 2.5, "y_ft": 1.2, "px": 10, "py": 10, "score": 0.9},
    ])
    out = PB.merge_belief_with_detections(det, belief)
    row = out[out["frame"] == 2].iloc[0]
    assert abs(float(row["x_ft"]) - 2.5) < 1e-6
    assert bool(row["observed"]) is True


def test_gap_forecast_holdout_scores_reappear():
    """Coast along +x; hold out reappear; forecast err should beat stay-put coast when v known."""
    H = np.eye(3, dtype=np.float64)
    rows = []
    for i, x in enumerate([0.0, 2.0, 4.0, 6.0]):
        f = i * 4
        rows.append({
            "frame": f, "t": f / 60.0, "px": 100.0, "py": 100.0,
            "x_ft": x, "y_ft": 0.0, "score": 0.9,
        })
    # ~0.5s blackout then reappear further along trajectory
    rows.append({
        "frame": 60, "t": 1.0, "px": 100.0, "py": 100.0,
        "x_ft": 16.0, "y_ft": 0.0, "score": 0.85,
    })
    pk = pd.DataFrame(rows)
    Hmap = {f: H.copy() for f in range(0, 64, 2)}
    gaps = PB.evaluate_gap_forecasts(
        pk, players_df=None, sticks_by_frame={}, H_i2f_map=Hmap,
        frame_wh=(1280, 720), fps=60.0, min_gap_s=0.2, min_obs_score=0.65,
    )
    assert len(gaps) >= 1
    g = gaps.iloc[-1]
    assert float(g["gap_s"]) >= 0.2
    assert np.isfinite(g["err_ft"])
    # Prediction should land somewhere near the reappear (within a stick-length band)
    assert float(g["err_ft"]) < 25.0
    summary = PB.summarize_gap_forecasts(gaps)
    assert summary["n_gaps"] >= 1
    assert "median_err_ft" in summary


def test_release_to_pass_when_leaving_pocket():
    st = PB.PuckState(
        x=10.0, y=5.0, vx=30.0, vy=2.0, mode="CARRY_POCKET",
        owner_tid=1, owner_team="HOME", dark_s=0.50,
        x_lock=10.0, y_lock=5.0,
    )
    # Owner far behind; teammate ahead in velocity cone
    near = [
        (1, "HOME", 12.0, 8.0, 5.0),
        (2, "HOME", 25.0, 35.0, 6.0),
    ]
    out = PB._try_release(st, near, blade_near=None, attack_gx={"HOME": 89.0})
    assert out.mode in ("PASS_LANE", "SHOT_FLIGHT", "LOOSE_SLIDE")
    assert out.mode != "CARRY_POCKET"
    # Short dark hole must NOT release
    st2 = PB.PuckState(
        x=10.0, y=5.0, vx=30.0, vy=2.0, mode="CARRY_POCKET",
        owner_tid=1, owner_team="HOME", dark_s=0.10,
        x_lock=10.0, y_lock=5.0,
    )
    out2 = PB._try_release(st2, near, blade_near=None, attack_gx={"HOME": 89.0})
    assert out2.mode == "CARRY_POCKET"


def test_blade_whip_imparts_pass_velocity():
    """Glued blade then whip away → PASS/SHOT with stick impulse, not stuck in pocket."""
    st = PB.PuckState(
        x=20.0, y=10.0, vx=5.0, vy=1.0, mode="ON_STICK",
        owner_tid=1, owner_team="HOME", dark_s=0.18,
        x_lock=20.0, y_lock=10.0,
        blade_x=22.0, blade_y=10.5, blade_vx=50.0, blade_vy=8.0, blade_t=1.0,
        glued_blade=True, glued_s=0.20, blade_updates=3,
        owner_fx=18.0, owner_fy=10.0,
    )
    near = [
        (1, "HOME", 3.0, 18.0, 10.0),
        (2, "HOME", 30.0, 50.0, 12.0),
    ]
    out = PB._detect_stick_player_release(
        st, near=near, blade_near=None, attack_gx={"HOME": 89.0}, dt=1 / 30,
    )
    assert out is not None
    assert out.mode in ("PASS_LANE", "SHOT_FLIGHT", "LOOSE_SLIDE")
    assert math.hypot(out.vx, out.vy) >= 25.0  # impulse from blade


def test_pocket_exit_from_owner_separation():
    st = PB.PuckState(
        x=28.0, y=8.0, vx=24.0, vy=2.0, mode="CARRY_POCKET",
        owner_tid=1, owner_team="AWAY", dark_s=0.35,
        x_lock=18.0, y_lock=8.0,
        glued_blade=True, glued_s=0.30,
        owner_fx=15.0, owner_fy=8.0, owner_vx=2.0, owner_vy=0.0,
        blade_vx=0.0, blade_vy=0.0,
    )
    near = [
        (1, "AWAY", 13.0, 15.0, 8.0),  # owner well behind
        (3, "AWAY", 28.0, 52.0, 10.0),
    ]
    out = PB._detect_stick_player_release(
        st, near=near, blade_near=None, attack_gx={"AWAY": -89.0}, dt=1 / 30,
    )
    assert out is not None
    assert out.mode in ("PASS_LANE", "SHOT_FLIGHT", "LOOSE_SLIDE")


def test_blade_gate_rejects_far_wrong_stick():
    st = PB.PuckState(x=0.0, y=0.0, vx=20.0, vy=0.0, mode="LOOSE_SLIDE", sigma=2.0, dark_s=0.5)
    # Blade 8ft lateral opposite coast — must reject
    blades = [(0.5, 8.0, 0.8, "AWAY"), (15.0, 0.2, 0.7, "HOME")]
    sel = PB._select_blade(st, blades, blade_scale=1.0)
    # Forward blade along +x should win if within gate, else None
    if sel is not None:
        assert sel[0] > 5.0  # not the lateral wrong stick


def test_far_side_weak_h_softens_blade():
    boost, scale = PB._geom_uncertainty(40.0, 0.7, dark_s=0.5)
    assert boost >= 2.0
    assert scale < 0.4
    # Short hole on far side keeps more blade authority
    _, scale_short = PB._geom_uncertainty(40.0, 0.7, dark_s=0.05)
    assert scale_short > scale
    boost2, scale2 = PB._geom_uncertainty(-40.0, 0.1, dark_s=0.5)
    assert boost2 < boost
    assert scale2 > scale


def test_zoom_fov_raises_blade_scale():
    _, wide = PB._geom_uncertainty(0.0, 0.1, dark_s=0.2, fov_ft=110.0)
    _, zoom = PB._geom_uncertainty(0.0, 0.1, dark_s=0.2, fov_ft=48.0)
    assert zoom > wide
    # Far+weak still floors even when zoomed
    _, far_zoom = PB._geom_uncertainty(40.0, 0.7, dark_s=0.3, fov_ft=48.0)
    assert far_zoom < 0.35


def test_back_smooth_pulls_toward_reappear():
    rows = [
        {"frame": 0, "x_ft": 0.0, "y_ft": 0.0, "observed": True, "px": 0.0, "py": 0.0},
        {"frame": 2, "x_ft": 50.0, "y_ft": 0.0, "observed": False, "px": 0.0, "py": 0.0},  # wild fill
        {"frame": 4, "x_ft": 10.0, "y_ft": 0.0, "observed": True, "px": 0.0, "py": 0.0},
    ]
    out = PB._back_smooth_dark_segments(rows, blend=0.80)
    # Mid frame should move toward linear 0→10 (≈5) away from wild 50
    assert float(out[1]["x_ft"]) < 40.0
    assert float(out[1]["x_ft"]) > 0.0


def test_gap_kind_occlusion_vs_play_change():
    H = np.eye(3, dtype=np.float64)
    # Occlusion: reappear near last
    pk_occ = pd.DataFrame([
        {"frame": 0, "t": 0.0, "px": 0, "py": 0, "x_ft": 0.0, "y_ft": 0.0, "score": 0.9},
        {"frame": 4, "t": 4 / 60.0, "px": 0, "py": 0, "x_ft": 1.0, "y_ft": 0.0, "score": 0.9},
        {"frame": 40, "t": 40 / 60.0, "px": 0, "py": 0, "x_ft": 3.0, "y_ft": 1.0, "score": 0.9},
    ])
    # Play-change: large displacement
    pk_pc = pd.DataFrame([
        {"frame": 0, "t": 0.0, "px": 0, "py": 0, "x_ft": 0.0, "y_ft": 0.0, "score": 0.9},
        {"frame": 4, "t": 4 / 60.0, "px": 0, "py": 0, "x_ft": 2.0, "y_ft": 0.0, "score": 0.9},
        {"frame": 40, "t": 40 / 60.0, "px": 0, "py": 0, "x_ft": 40.0, "y_ft": 5.0, "score": 0.9},
    ])
    Hmap = {f: H.copy() for f in range(0, 44, 2)}
    g_occ = PB.evaluate_gap_forecasts(pk_occ, H_i2f_map=Hmap, fps=60.0, min_gap_s=0.2)
    g_pc = PB.evaluate_gap_forecasts(pk_pc, H_i2f_map=Hmap, fps=60.0, min_gap_s=0.2)
    assert len(g_occ) >= 1 and g_occ.iloc[-1]["gap_kind"] == "occlusion"
    assert len(g_pc) >= 1 and g_pc.iloc[-1]["gap_kind"] == "play_change"
    summ = PB.summarize_gap_forecasts(pd.concat([g_occ, g_pc], ignore_index=True))
    assert summ.get("occlusion") is not None
    assert summ.get("play_change") is not None


def test_med_gap_rim_preserves_board_speed():
    """0.5s+ dark along boards should engage BOARD_RIM without killing vx."""
    st = PB.PuckState(
        x=-40.0, y=35.0, vx=25.0, vy=0.5, mode="LOOSE_SLIDE",
        dark_s=0.6, sigma=2.0,
    )
    out = PB._propagate(st, dt=1.0 / 30.0, attack_gx=None)
    assert abs(out.vx) >= 20.0  # friction soft on rim path
    st2 = PB._pick_mode(
        out, has_obs=False, blade_near=None, near=[], n_near6=0,
        attack_gx=None, blade_scale=1.0,
    )
    assert st2.mode == "BOARD_RIM"


def test_cross_ice_kills_sticky_rim():
    """Off-boards skater/blade cues must drop BOARD_RIM (not latch y→±42)."""
    st = PB.PuckState(
        x=0.0, y=36.0, vx=30.0, vy=-8.0, mode="BOARD_RIM",
        dark_s=0.5, rim_s=0.3, sigma=3.0,
    )
    near = [(1, "HOME", 10.0, 5.0, 5.0)]  # skater well inside
    blades = [(4.0, 4.0, 0.7, "HOME")]
    hold, rim_s = PB._rim_evidence(st, near, blades, dt=1 / 30)
    assert hold is False
    assert rim_s == 0.0


def test_direction_from_release_overrides_wrong_coast():
    """Stick whip anti-aligned with coast → impulse wins (vx sign flip)."""
    st = PB.PuckState(
        x=10.0, y=5.0, vx=25.0, vy=0.0, mode="ON_STICK",
        owner_tid=1, owner_team="HOME", dark_s=0.12,
        blade_updates=3, glued_blade=True, glued_s=0.15,
        blade_x=12.0, blade_y=5.0, blade_vx=-50.0, blade_vy=2.0,
        owner_fx=8.0, owner_fy=5.0,
    )
    near = [(1, "HOME", 3.0, 8.0, 5.0), (2, "HOME", 30.0, -20.0, 5.0)]
    out = PB._apply_release(
        st, near, {"HOME": -89.0},
        impulse_vx=-50.0, impulse_vy=2.0, reason="blade_whip",
        blades=[],
    )
    assert out.vx < 0  # flipped from +25 coast


def test_closing_receiver_prefers_lane_teammate():
    st = PB.PuckState(
        x=0.0, y=0.0, vx=30.0, vy=0.0, mode="PASS_LANE",
        owner_tid=1, owner_team="HOME",
    )
    near = [
        (1, "HOME", 2.0, -2.0, 0.0),   # owner behind
        (2, "HOME", 40.0, 40.0, 20.0), # lateral — not on lane
        (3, "HOME", 25.0, 28.0, 1.0),  # ahead on lane
    ]
    blades = [(27.0, 1.5, 0.8, "HOME")]
    aim = PB._closing_receiver_aim(st, near, blades)
    assert aim is not None
    assert abs(aim[0] - 28.0) < 1.0


def test_long_gap_inflates_sigma_and_drops_aim():
    st = PB.PuckState(
        x=10.0, y=5.0, vx=20.0, vy=0.0, mode="PASS_LANE",
        dark_s=2.2, sigma=3.0, aim_x=50.0, aim_y=5.0,
        x_lock=10.0, y_lock=5.0,
    )
    near = [(1, "HOME", 8.0, 12.0, 6.0)]
    out = PB._apply_long_gap_honesty(st, near)
    assert out.sigma >= 6.5
    assert out.mode == "LOOSE_SLIDE"
    assert not np.isfinite(out.aim_x)


def test_crease_pad_bounce_uses_goalie():
    st = PB.PuckState(
        x=86.0, y=3.0, vx=40.0, vy=5.0, mode="SHOT_FLIGHT",
        dark_s=0.5, sigma=2.0, aim_x=89.0, aim_y=0.0,
    )
    pl = pd.DataFrame([{
        "track_id": 99, "team": "AWAY", "role_cid": 3,
        "foot_x_ft": 89.0, "foot_y_ft": 2.0,
    }])
    out = PB._apply_crease_pad_bounce(st, pl)
    assert out.vx < 40.0  # pad killed inbound speed
    assert abs(out.y) <= PB.CREASE_Y + 1.5


def test_crease_short_occlusion_no_traffic_mode():
    """Short crease blackout must not invent CREASE_TRAFFIC / goal-line teleport."""
    st = PB.PuckState(
        x=80.0, y=-12.0, vx=5.0, vy=0.0, mode="LOOSE_SLIDE",
        dark_s=0.20, sigma=2.0,
    )
    pl = pd.DataFrame([{
        "track_id": 99, "team": "AWAY", "role_cid": 3,
        "foot_x_ft": 89.0, "foot_y_ft": 2.0,
    }])
    out = PB._apply_crease_pad_bounce(st, pl)
    assert out.mode == "LOOSE_SLIDE"
    assert abs(out.x - 80.0) < 1.0


def test_weak_cues_trust_coast_not_pass():
    """Weak receiver / no whip → LOOSE_SLIDE (don't beat a good coast)."""
    st = PB.PuckState(
        x=10.0, y=5.0, vx=20.0, vy=0.0, mode="ON_STICK",
        owner_tid=1, owner_team="HOME", dark_s=0.3,
        blade_updates=1, glued_blade=True, glued_s=0.1,
    )
    near = [(1, "HOME", 3.0, 8.0, 5.0), (2, "HOME", 40.0, 20.0, 25.0)]
    out = PB._apply_release(
        st, near, {"HOME": 89.0},
        impulse_vx=15.0, impulse_vy=2.0, reason="legacy_disp", blades=[],
    )
    assert out.mode == "LOOSE_SLIDE"


def test_false_blade_disagrees_with_coast():
    st = PB.PuckState(x=50.0, y=10.0, vx=-30.0, vy=0.0, mode="LOOSE_SLIDE", dark_s=0.2)
    # Blade behind / opposite coast
    assert PB._blade_agrees_with_coast(st, 56.0, 10.0) is False
    assert PB._blade_agrees_with_coast(st, 48.0, 10.5) is True


def test_shot_speed_capped_to_net_range():
    st = PB.PuckState(
        x=40.0, y=0.0, vx=150.0, vy=0.0, mode="SHOT_FLIGHT",
        aim_x=89.0, aim_y=0.0,
    )
    out = PB._cap_shot_speed(st)
    assert math.hypot(out.vx, out.vy) < 150.0
    assert math.hypot(out.vx, out.vy) >= 40.0


def test_pass_vetoed_off_coast_ray():
    """Coherent coast + off-ray receiver → stay LOOSE (don't burn a good coast)."""
    st = PB.PuckState(
        x=-20.0, y=14.0, vx=-28.0, vy=-8.0, mode="ON_STICK",
        owner_tid=1, owner_team="AWAY", dark_s=0.2,
        blade_updates=3, glued_blade=True, glued_s=0.2,
        blade_vx=-30.0, blade_vy=-8.0,
    )
    # Teammate off to the side (not on coast ray toward -x)
    near = [
        (1, "AWAY", 3.0, -18.0, 14.0),
        (2, "AWAY", 25.0, -22.0, -20.0),
    ]
    out = PB._apply_release(
        st, near, {"AWAY": -89.0},
        impulse_vx=-30.0, impulse_vy=-8.0, reason="blade_whip",
        blades=[(-21.0, -18.0, 0.8, "AWAY")],
    )
    # Either LOOSE (veto) or PASS only if aim stayed on ray
    if out.mode == "PASS_LANE":
        assert PB._aim_on_coast_ray(st, out.aim_x, out.aim_y)


def test_crease_runaway_damped():
    st = PB.PuckState(
        x=80.0, y=-12.0, vx=55.0, vy=-10.0, mode="LOOSE_SLIDE",
        dark_s=0.20, x_lock=80.0, y_lock=-12.0,
    )
    out = PB._damp_crease_runaway(st)
    assert out.vx < 25.0
    assert abs(out.x - 80.0) < 5.0


def test_handoff_prefers_skater_blade():
    st = PB.PuckState(
        x=0.0, y=0.0, vx=5.0, vy=0.0, mode="LOOSE_SLIDE",
        owner_tid=1, owner_team="HOME", dark_s=0.3,
        x_lock=0.0, y_lock=0.0, vx_lock=5.0, vy_lock=0.0,
    )
    near = [
        (1, "HOME", 20.0, -5.0, 0.0),
        (2, "HOME", 15.0, 18.0, 1.0),
    ]
    blades = [(17.5, 1.0, 0.8, "HOME")]
    hand = PB._possession_chain_blade(st, near, blades, min_leave_ft=10.0)
    assert hand is not None
    assert hand[4] == 2  # new owner skater


def test_possession_chain_ignores_occlusion_local_stick():
    """Stick still near lock coast must NOT fire chain (protect occlusion)."""
    st = PB.PuckState(
        x=10.0, y=0.0, vx=8.0, vy=0.0, mode="LOOSE_SLIDE",
        owner_tid=1, owner_team="HOME", dark_s=0.2,
        x_lock=10.0, y_lock=0.0, vx_lock=8.0, vy_lock=0.0,
    )
    near = [(1, "HOME", 2.0, 11.0, 0.5)]
    blades = [(11.5, 0.4, 0.8, "HOME")]
    assert PB._possession_chain_blade(st, near, blades, min_leave_ft=12.0) is None


def test_possession_chain_follows_cross_ice_pass():
    """Progressive blade walk from lock seed → engage across ice (orphan OK)."""
    st = PB.PuckState(
        x=50.0, y=15.0, vx=-35.0, vy=-3.0, mode="LOOSE_SLIDE",
        owner_tid=1, owner_team="HOME", dark_s=0.10,
        x_lock=50.0, y_lock=15.0, vx_lock=-35.0, vy_lock=-3.0,
    )
    near = [(1, "HOME", 2.0, 49.0, 15.0)]
    blades = [(49.5, 15.0, 0.85, "HOME")]
    assert PB._possession_chain_step(st, near, blades, dt=1 / 30) is None
    assert np.isfinite(st.seed_bx)
    # Walk seed outward in hops (sparse stick frames)
    path = [(42.0, 14.5, 0.18), (34.0, 13.5, 0.24), (26.0, 12.5, 0.30)]
    out = None
    for bx, by, dark in path:
        st.dark_s = dark
        st.x = (st.x + bx) * 0.5
        st.y = (st.y + by) * 0.5
        out = PB._possession_chain_step(st, [], [(bx, by, 0.9, "HOME")], dt=1 / 30)
        if out is not None:
            st = out
    assert out is not None
    assert out.x < 40.0
    assert out.chain_tid >= 0


def test_possession_chain_handoff_to_teammate():
    """Belief lagging on coast; walked seed hops to receiver blade → catch up."""
    st = PB.PuckState(
        x=45.0, y=14.5, vx=-40.0, vy=-4.0, mode="LOOSE_SLIDE",
        owner_tid=1, owner_team="HOME", dark_s=0.28,
        x_lock=50.0, y_lock=15.0, vx_lock=-40.0, vy_lock=-4.0,
        seed_tid=1, seed_bx=36.0, seed_by=13.5,  # already walked off lock
    )
    near = [(2, "HOME", 5.0, 22.0, 12.0)]
    blades = [(22.0, 12.0, 0.9, "HOME")]
    out = PB._possession_chain_step(st, near, blades, dt=1 / 30)
    assert out is not None
    assert out.x < 35.0


def test_possession_chain_ignores_far_lateral_occlusion_junk():
    """Occlusion pile: don't jump to a lateral stick 20ft off the coast."""
    st = PB.PuckState(
        x=50.0, y=0.0, vx=8.0, vy=0.0, mode="LOOSE_SLIDE",
        dark_s=0.25, x_lock=50.0, y_lock=0.0, vx_lock=8.0, vy_lock=0.0,
        seed_tid=1, seed_bx=50.0, seed_by=0.0,
    )
    near = [(9, "AWAY", 20.0, 50.0, 22.0)]
    blades = [(50.0, 22.0, 0.9, "AWAY")]  # pure lateral, far from belief
    assert PB._possession_chain_step(st, near, blades, dt=1 / 30) is None


def test_seed_velocity_winsorizes_hole_spans():
    """Hole-spanning intervals must not seed 150–400 ft/s lock vel."""
    xs = [50.0, 49.5, 49.0, 10.0]
    ys = [0.0, -0.2, -0.4, 5.0]
    ts = [0.0, 0.033, 0.066, 0.40]  # last dt=0.334s hole
    vx, vy = PB._seed_velocity_multi(xs, ys, ts)
    assert math.hypot(vx, vy) < 60.0  # winsorized, not ~120
    assert vx < 0.0  # hole-span direction dominates


def test_seed_velocity_skips_one_frame_id_flip():
    xs = [-32.6, -32.65, -19.6]
    ys = [32.8, 32.79, 31.0]
    ts = [0.0, 0.033, 0.066]  # last jump ~391 ft/s
    vx, vy = PB._seed_velocity_multi(xs, ys, ts)
    assert math.hypot(vx, vy) < 30.0


def test_seed_velocity_caps_short_frame_jitter():
    """Consecutive-frame 90–180 ft/s jitter must not seed high lock vel."""
    xs = [-86.9, -83.8, -77.5, -71.6, -66.0]
    ys = [-20.1, -23.2, -29.5, -35.4, -41.0]
    ts = [0.0, 0.033, 0.066, 0.099, 0.132]
    vx, vy = PB._seed_velocity_multi(xs, ys, ts)
    assert math.hypot(vx, vy) <= 72.0


def test_seed_velocity_drops_absurd_inter_obs_gaps():
    """dt>1.5s intervals are unrelated plays — ignore them in the seed."""
    xs = [-94.0, -93.7, -93.5, -84.4]
    ys = [-17.8, -17.6, -17.4, -26.9]
    ts = [0.0, 0.033, 0.066, 25.5]
    vx, vy = PB._seed_velocity_multi(xs, ys, ts)
    assert math.hypot(vx, vy) < 20.0


def test_seed_velocity_prefers_hole_span_over_post_hole_jitter():
    """After ID flip + hole-span, post-reappear crawl must not flip coast sign."""
    # slow, ID flip (~391 ft/s), hole-span toward −x, brief +y crawl
    xs = [-44.5, -44.4, -31.0, -56.0, -55.3]
    ys = [24.0, 23.9, 22.0, 26.0, 27.4]
    ts = [0.0, 0.033, 0.066, 0.50, 0.533]
    vx, vy = PB._seed_velocity_multi(xs, ys, ts)
    assert vx < -20.0


def test_seed_velocity_keeps_coherent_high_isp_release():
    """Agreeing high-isp burst is a real release — must not drop as ID flip.

    Cold truth (f2408): early crawl anti-truth, then 3 frames of ~170 ft/s toward
    truth. Dropping the burst left only the wrong-signed crawl.
    """
    xs = [-95.75, -96.19, -96.64, -93.38, -90.11, -86.9]
    ys = [-28.99, -32.02, -35.06, -29.72, -24.77, -20.14]
    ts = [0.0, 0.033, 0.066, 0.099, 0.132, 0.165]
    vx, vy = PB._seed_velocity_multi(xs, ys, ts)
    # Truth leave ≈ (+9.9, +10.4) — seed must agree, not the early −y crawl
    assert vx > 0.0 and vy > 0.0
    assert math.hypot(vx, vy) >= 40.0


def test_seed_velocity_prefers_carry_to_release_reverse():
    """Sustained carry then short reverse step → seed the release, not the carry."""
    xs = [-86.73, -84.46, -82.2, -79.93, -77.66, -78.04]
    ys = [2.82, 2.08, 1.34, 0.6, -0.14, -0.51]
    ts = [0.0, 0.033, 0.066, 0.099, 0.132, 0.165]
    vx, vy = PB._seed_velocity_multi(xs, ys, ts)
    # Last step (−0.38, −0.37); truth leave ≈ (−21, −10)
    assert vx < 0.0 and vy < 0.0


def test_assoc_score_in_unit_interval():
    import puck_assoc as PA
    p = PA.score_blade(
        bx=30.0, by=5.0, bsc=0.8, tid=-1,
        lx=0.0, ly=0.0, cvx=20.0, cvy=0.0, dark_s=0.3,
    )
    assert 0.0 <= p <= 1.0


def test_pixel_pass_cue_prefers_leave_blade():
    import puck_pixel_flow as PPF
    cues = [
        {"x_ft": 5.0, "y_ft": 0.0, "score": 0.95, "bsc": 0.9},
        {"x_ft": 28.0, "y_ft": 16.0, "score": 0.72, "bsc": 0.8},
    ]
    hit = PPF.best_pass_cue(
        cues, lx=0.0, ly=0.0, cvx=40.0, cvy=0.0, dark_s=0.35,
        min_leave=14.0, min_score=0.5,
    )
    assert hit is not None and hit["x_ft"] == 28.0


def test_pixel_hard_snap_moves_pass_hyp():
    st = PB.PuckState(
        x=10.0, y=0.0, vx=40.0, vy=0.0, mode="LOOSE_SLIDE",
        dark_s=0.40, x_lock=10.0, y_lock=0.0, vx_lock=40.0, vy_lock=0.0,
    )
    cues = [{"x_ft": 32.0, "y_ft": 18.0, "score": 0.85, "bsc": 0.8}]
    out = PB._dark_soft_obs_pass_hyp(st, [], [], dt=1 / 30, pixel_cues=cues)
    assert out.x > 25.0
    assert out.mode == "PASS_LANE"
    assert out.chain_tid == 0


def test_pick_pass_blade_prefers_anti_coast_leave():
    blades = [
        (2.0, 0.5, 0.55, "HOME"),   # local pile
        (25.0, 18.0, 0.80, "HOME"),  # leave + cross-track
    ]
    hit = PB._pick_pass_blade(
        blades, [],
        lx=0.0, ly=0.0, cvx=40.0, cvy=0.0, dark_s=0.35,
    )
    assert hit is not None
    assert hit[0] == 25.0 and hit[1] == 18.0


def test_mht_defaults_to_primary_when_pass_weak():
    """With no blades, open-loop must stay on lock-ballistic primary."""
    st0 = PB.PuckState(
        x=10.0, y=0.0, vx=20.0, vy=0.0, mode="LOOSE_SLIDE",
        t=0.0, frame=0, dark_s=0.0, x_lock=10.0, y_lock=0.0, vx_lock=20.0, vy_lock=0.0,
    )
    frames = [2, 4, 6, 8]
    out = PB._open_loop_forecast(
        st0, frames, fps=30.0, pl_by_f={}, sticks_by_frame={},
        H_i2f_map={}, frame_wh=(1280, 720), attack_gx=None,
    )
    # ~20 ft/s * ~0.27s ≈ 5ft along +x from lock
    assert abs(out.y) < 3.0
    assert out.x > 10.0


def test_boost_coast_toward_onray_blade_accelerates():
    st = PB.PuckState(
        x=50.0, y=0.0, vx=20.0, vy=0.0, mode="LOOSE_SLIDE",
        dark_s=0.25, x_lock=50.0, y_lock=0.0, vx_lock=20.0, vy_lock=0.0,
    )
    # Blade 25ft down the +x coast ray
    blades = [(75.0, 1.0, 0.55, "AWAY")]
    out = PB._boost_coast_toward_onray_blade(st, blades, dt=1 / 30)
    assert out.vx > 25.0
    assert abs(out.x - 50.0) < 1e-6  # velocity-only; no position snap


def test_steer_vel_toward_leave_blade_no_position_snap():
    st = PB.PuckState(
        x=40.0, y=14.0, vx=-20.0, vy=0.0, mode="LOOSE_SLIDE",
        dark_s=0.22, x_lock=50.0, y_lock=15.0, vx_lock=-30.0, vy_lock=0.0,
        seed_bx=38.0, seed_by=13.5,
    )
    blades = [(49.0, 15.0, 0.40, "HOME"), (22.0, 12.0, 0.80, "HOME")]
    x0, y0 = st.x, st.y
    out = PB._steer_vel_toward_leave_blade(st, blades, [], dt=1 / 30)
    assert abs(out.x - x0) < 1e-6 and abs(out.y - y0) < 1e-6
    assert out.vx < -20.0  # steered further toward leave blade


def test_steer_vel_skips_slow_occlusion_coast():
    st = PB.PuckState(
        x=50.0, y=0.0, vx=8.0, vy=0.0, mode="LOOSE_SLIDE",
        dark_s=0.22, x_lock=50.0, y_lock=0.0, vx_lock=8.0, vy_lock=0.0,
        seed_bx=38.0, seed_by=0.0,
    )
    blades = [(20.0, 0.0, 0.85, "HOME")]
    out = PB._steer_vel_toward_leave_blade(st, blades, [], dt=1 / 30)
    assert out.vx == 8.0  # unchanged




def test_occlusion_coast_pull_corrects_wander():
    """Belief drifted off lock-ballistic coast → pull back (occlusion invariant)."""
    st = PB.PuckState(
        x=90.0, y=-25.0, vx=40.0, vy=-20.0, mode="LOOSE_SLIDE",
        dark_s=0.25, x_lock=80.0, y_lock=-12.0, vx_lock=5.0, vy_lock=0.0,
    )
    out = PB._pull_to_occlusion_coast(st)
    # Should move toward ~80 + 5*0.25 = 81.25, y=-12
    assert abs(out.x - 90.0) > 2.0
    assert out.x < 88.0
    assert abs(out.y + 12.0) < abs(-25.0 + 12.0)
