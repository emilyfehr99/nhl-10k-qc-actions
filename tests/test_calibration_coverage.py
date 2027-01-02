import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "hockey_research"))
sys.path.insert(0, str(ROOT))


def _ident_shift(H, ka, kb):
    return H + 0.0


def test_flow_fill_seeds_whole_shot_from_one_calibrated_frame():
    # Condensed NYI@PIT chunk 4: per-frame solves left most frames empty and the whole shot uncalibrated.
    from hockey_research.render_nhl_broadcast import _flow_fill_shot

    f_idx = list(range(100, 120))
    H = {f: None for f in f_idx}
    H[110] = np.eye(3)
    meth = {110: "feature_fb"}
    res = {}
    n = _flow_fill_shot(H, meth, res, f_idx, 0, 20, None, {}, (720, 1280), propagate=_ident_shift)
    assert n == 19
    assert all(H[f] is not None for f in f_idx)
    assert meth[100] == "seed_flow" and meth[119] == "seed_flow" and meth[110] == "feature_fb"


def test_flow_fill_stops_at_broken_flow_and_respects_max_steps():
    from hockey_research.render_nhl_broadcast import _flow_fill_shot

    f_idx = list(range(10))
    H = {f: None for f in f_idx}
    H[0] = np.eye(3)
    meth = {0: "ba_ptz"}

    def prop(Hp, ka, kb):
        return None if kb == 4 else Hp

    n = _flow_fill_shot(H, meth, {}, f_idx, 0, 10, None, {}, (720, 1280), propagate=prop)
    assert n == 3 and H[4] is None and H[9] is None

    H2 = {f: None for f in f_idx}
    H2[0] = np.eye(3)
    n2 = _flow_fill_shot(H2, {0: "ba_ptz"}, {}, f_idx, 0, 10, None, {}, (720, 1280), max_steps=2, propagate=_ident_shift)
    assert n2 == 2 and H2[3] is None


def test_discontinuous_homography_is_replaced_by_flow_continuation():
    """ANA@SJS 6382641432112: BA jumps 11 ft at f902 and 20 ft at f956.

    Adjacent solves that stay with the camera continuation are kept. A solve that
    jumps past the measured stable band is replaced by the flow H. The puck pixel
    is not part of this gate.
    """
    from hockey_research.render_nhl_broadcast import _replace_discontinuous_homographies

    # Pixel-to-feet map that passes validate_homography: +x projects right, +y down.
    base = np.array([[0.06, 0.0, -640.0 * 0.06], [0.0, 0.10, -396.0 * 0.10], [0.0, 0.0, 1.0]])
    jumped = base.copy()
    jumped[0, 2] += 12.0
    f_idx = [0, 2, 4, 6]
    H = {0: base.copy(), 2: base.copy(), 4: jumped.copy(), 6: jumped.copy()}
    meth = {f: "ba_ptz" for f in f_idx}
    res = {f: None for f in f_idx}

    def prop(Hp, ka, kb):
        return base.copy()

    n = _replace_discontinuous_homographies(
        H, meth, res, f_idx, [(0, 4)], None, {}, (720, 1280), propagate=prop,
    )
    assert n == 2
    assert meth[0] == "ba_ptz" and meth[2] == "ba_ptz"
    assert meth[4] == "flow_cont" and meth[6] == "flow_cont"
    assert abs(float(H[4][0, 2]) - float(base[0, 2])) < 1e-9
    assert abs(float(H[6][0, 2]) - float(base[0, 2])) < 1e-9
    assert abs(float(H[2][0, 2]) - float(base[0, 2])) < 1e-9


def test_calib_stats_and_low_chunk_flag():
    import full_game as FG

    meta = {"h_method": {str(f): ("none" if f < 70 else "ba_ptz") for f in range(0, 100)}}
    cb = FG.calib_stats(meta, 50, 100)
    assert cb["frames"] == 50 and cb["calibrated"] == 30 and cb["pct"] == 60.0
    chunks = [
        {"chunk": 0, "calib": cb, "puck_rows": 10},
        {"chunk": 1, "calib": {"frames": 50, "calibrated": 0, "pct": 0.0, "methods": {"none": 50}}, "puck_rows": 0},
    ]
    lines, low = FG.calib_section(chunks, 3, min_pct=50)
    assert low == [1, 2]  # 0% chunk + missing chunk 2 (failed runner)
    assert "30%" in lines[0]


def test_projected_rink_labels_top_down_camera():
    import cvfh_selftrain as S

    # Top-down camera: 5 px per ft, rink centred in a 1100x500 image.
    s, w, h = 5.0, 1100, 500
    H_i2f = np.array([[1 / s, 0, -w / (2 * s)], [0, 1 / s, -h / (2 * s)], [0, 0, 1.0]])
    m = S.project_masks(H_i2f, (h, w))
    col = lambda x_ft: int(round(w / 2 + s * x_ft))
    assert m["BlueLine"][h // 2, col(25)] and m["BlueLine"][h // 2, col(-25)]
    assert m["RedCenterLine"][h // 2, col(0)]
    assert m["GoalLine"][h // 2, col(89)] and not m["GoalLine"][h // 2, col(80)]
    assert m["RedCircle"][int(h / 2 + s * 22), col(69)]
    assert m["BlueCircle"][h // 2, col(0)]
    assert m["GoalZone"][h // 2, col(86)] and not m["GoalZone"][h // 2, col(92)]
    assert m["GoalLine"][h // 2].sum() >= 2 * S.MIN_LINE_PX - 2  # 2-in line widened to trainable width
    cls = {int(l.split()[0]) for l in S.masks_to_yolo(m, (h, w))}
    assert cls == {S.CID[n] for n in ("BlueCircle", "BlueLine", "GoalLine", "GoalZone", "RedCenterLine", "RedCircle", "Rink")}


def test_rink_iou_rejects_misaligned_homography():
    import cvfh_selftrain as S

    a = np.zeros((10, 10), np.uint8); a[2:8, 2:8] = 1
    assert S.rink_iou(a, a) == 1.0
    assert S.rink_iou(a, None) == 0.0
    b = np.zeros_like(a); b[5:10, 5:10] = 1
    assert S.rink_iou(a, b) < S.MIN_RINK_IOU


def test_network_retry_recovers_from_timeouts():
    import qc_few_clips as Q

    calls = {"n": 0}

    def flaky():
        calls["n"] += 1
        if calls["n"] < 3:
            raise TimeoutError("The read operation timed out")
        return "ok"

    assert Q.with_retry(flaky, base_s=0.0) == "ok" and calls["n"] == 3
