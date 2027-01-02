"""Full broadcast CV pipeline + Global Fixed-Tripod PTZ-BA + Viterbi puck + micro-event & tactical actions renderer."""
from __future__ import annotations

import argparse
import json
import logging
import math
import os
import shutil
import subprocess
import sys
import time
import warnings
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from ultralytics import YOLO

# Ultralytics prints a WARNING line on every predict for deprecated kwargs — keep logs readable
warnings.filterwarnings("ignore", message=".*half.*deprecated.*")
logging.getLogger("ultralytics").setLevel(logging.ERROR)
logging.getLogger("segmentation_processor").setLevel(logging.WARNING)

HERE = Path(__file__).resolve().parent
# Portable runs (Colab/local/Kaggle): HOCKEY_WEIGHTS_DIR points at the weights root
# (sibling of hockey_research: yolo_ultralytics/, rfdetr/, yolo11m.pt, …).
WEIGHTS = Path(__import__("os").environ.get("HOCKEY_WEIGHTS_DIR", str(HERE.parent))).expanduser().resolve()
sys.path.insert(0, str(HERE))
import events as EV  # noqa: E402
import render_modern as RM  # noqa: E402
import rink as RINK  # noqa: E402
import rink_tracker as RT  # noqa: E402
import puck_crop as PCROP  # noqa: E402
import scorebug as SB  # noqa: E402
import rink_visibility as RV  # noqa: E402
import puck_board as PBORD  # noqa: E402
import puck_body as PBODY  # noqa: E402
import systems as SYS  # noqa: E402

# Fallback telemetry: every rescue path records what fired, where, and how much
# it covered. Dumped to cache/fallbacks.json so QC can rank which situations
# (uncalibrated angles, occlusions, replays) the primary model still misses.
FALLBACK_TELEMETRY: list[dict] = []


def _fb(kind: str, **fields) -> None:
    rec = {"kind": kind, **{k: v for k, v in fields.items() if v is not None}}
    FALLBACK_TELEMETRY.append(rec)
    brief = " ".join(f"{k}={v}" for k, v in rec.items() if k != "kind")
    print(f"FALLBACK[{kind}] {brief}", flush=True)


def _dump_fallbacks(cache: Path) -> None:
    try:
        cache.mkdir(parents=True, exist_ok=True)
        (cache / "fallbacks.json").write_text(json.dumps(FALLBACK_TELEMETRY, indent=2, default=str))
    except Exception as e:
        print(f"FALLBACK_DUMP_FAILED: {e}", flush=True)


def _apply_continuous_puck_belief(
    pk_df: pd.DataFrame,
    pl_df: pd.DataFrame,
    sticks_by_frame: dict,
    H_i2f_map: dict,
    frame_wh: tuple[int, int],
    fps: float,
    res_map: dict | None = None,
) -> pd.DataFrame:
    """Mode-conditioned physics belief so the puck never disappears across YOLO holes."""
    try:
        import puck_belief as PB
    except ImportError:
        print("PUCK_BELIEF SKIPPED: module not in this checkout", flush=True)
        _fb("puck_belief", status="module_missing")
        return pk_df
    if pk_df is None or not len(pk_df):
        return pk_df
    # Seed belief from direct detections only. Interpolated bridges and prior
    # fills must not re-enter as observations, including on cache reuse.
    pk_seed = PB.measurement_rows(pk_df)
    if pk_seed is None or not len(pk_seed):
        return pk_df
    try:
        agx = EV._infer_attack_nets(pl_df) if pl_df is not None and len(pl_df) else {}
    except Exception:
        agx = {}
    # Homography residual → far-side / weak-H blade gating inside CPB
    res_clean: dict[int, float] = {}
    if res_map:
        for k, v in res_map.items():
            if v is not None and np.isfinite(float(v)):
                res_clean[int(k)] = float(v)
    try:
        belief = PB.run_puck_belief(
            pk_seed,
            players_df=pl_df if pl_df is not None and len(pl_df) else None,
            sticks_by_frame=sticks_by_frame or {},
            H_i2f_map=H_i2f_map or {},
            frame_wh=frame_wh,
            fps=float(fps),
            attack_gx=agx,
            res_map=res_clean or None,
        )
    except Exception as e:
        print(f"PUCK_BELIEF FAILED: {e} — keeping raw detections", flush=True)
        _fb("puck_belief", status="failed", err=str(e)[:200])
        return pk_df
    if belief is None or not len(belief):
        _fb("puck_belief", status="empty")
        return pk_df
    out = PB.merge_belief_with_detections(pk_df, belief)
    if "t" not in out.columns:
        out["t"] = out["frame"].astype(float) / float(max(fps, 1.0))
    try:
        modes = out["puck_mode"].value_counts().to_dict() if "puck_mode" in out.columns else {}
        n_fill = int((~out["observed"].fillna(False)).sum()) if "observed" in out.columns else None
        _fb("puck_belief", status="ok", total=len(out), filled=n_fill, modes=modes)
    except Exception:
        pass
    return out


def _crop_lab(fr, x1, y1, x2, y2, fx1: float, fx2: float, fy1: float, fy2: float) -> np.ndarray:
    """Median Lab of a box sub-crop (fractions of box w/h), dropping ice fringe when >=30% non-ice."""
    fh, fw = fr.shape[:2]
    w, h = x2 - x1, y2 - y1
    crop = fr[int(max(0, y1 + fy1 * h)):int(min(fh, y1 + fy2 * h)), int(max(0, x1 + fx1 * w)):int(min(fw, x1 + fx2 * w))]
    if crop.size < 9:
        return np.array([128.0, 128.0, 128.0], dtype=np.float32)
    lab_px = cv2.cvtColor(crop, cv2.COLOR_BGR2LAB).reshape(-1, 3).astype(np.float32)
    hsv_px = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV).reshape(-1, 3)
    non_ice = ~((hsv_px[:, 1] < 20) & (hsv_px[:, 2] > 205))
    use_px = lab_px[non_ice] if np.mean(non_ice) >= 0.30 else lab_px
    return np.median(use_px, axis=0)


def _bench_model(m, imgsz: int, n: int = 3) -> float:
    """Median seconds per 2-frame batch on a synthetic 720p frame (after warmup)."""
    fr = np.random.default_rng(0).integers(0, 255, (720, 1280, 3), dtype=np.uint8)
    m.predict([fr, fr], imgsz=int(imgsz), device="cpu", verbose=False)
    ts = []
    for _ in range(n):
        t0 = time.perf_counter()
        m.predict([fr, fr], imgsz=int(imgsz), device="cpu", verbose=False)
        ts.append(time.perf_counter() - t0)
    return float(np.median(ts))


def _infer_model(path: str | Path, imgsz: int):
    """Fastest CPU backend for this host: OpenVINO vs PyTorch, measured on the runner.

    OpenVINO throughput varies ~6x across hosted-runner CPU hosts (same clip,
    same wheels: 515s on one host, >1800s timeout on another), so the backend
    is chosen by a per-process micro-benchmark instead of assumed.
    """
    path = Path(path)
    if (sys.platform != "linux" or torch.cuda.is_available() or not path.is_file()
            or os.environ.get("HOCKEY_NO_OPENVINO")):
        return YOLO(str(path))
    ov_dir = path.with_name(path.stem + "_openvino_model")
    try:
        if not any(ov_dir.glob("*.xml")):
            print(f"OPENVINO EXPORT {path.name} imgsz={imgsz}", flush=True)
            YOLO(str(path)).export(format="openvino", imgsz=int(imgsz), dynamic=False)
        if any(ov_dir.glob("*.xml")):
            ov_m, pt_m = YOLO(str(ov_dir)), YOLO(str(path))
            t_ov, t_pt = _bench_model(ov_m, imgsz), _bench_model(pt_m, imgsz)
            use_ov = t_ov <= t_pt
            print(f"OPENVINO {path.name} bench ov={t_ov:.3f}s pt={t_pt:.3f}s -> {'ov' if use_ov else 'pt'}", flush=True)
            return ov_m if use_ov else pt_m
    except Exception as e:
        print(f"OPENVINO FALLBACK {path.name}: {e}", flush=True)
    return YOLO(str(path))


def _resolve_puck_det_weights() -> tuple[Path, int]:
    """Colab specialist puck weights: prefer v2 (@1280) when present, else shipped v1 (@960)."""
    v2 = WEIGHTS / "yolo_ultralytics/puck_det_v2.pt"
    v1 = WEIGHTS / "yolo_ultralytics/puck_det_v1.pt"
    if v2.exists():
        return v2, 1280
    if not v1.exists():
        raise FileNotFoundError(f"missing puck specialist weights: tried {v2} and {v1}")
    return v1, 960


def _iou_max(box: np.ndarray, boxes: np.ndarray) -> float:
    if len(boxes) == 0:
        return 0.0
    xx1 = np.maximum(box[0], boxes[:, 0])
    yy1 = np.maximum(box[1], boxes[:, 1])
    xx2 = np.minimum(box[2], boxes[:, 2])
    yy2 = np.minimum(box[3], boxes[:, 3])
    inter = np.maximum(0.0, xx2 - xx1) * np.maximum(0.0, yy2 - yy1)
    a1 = (box[2] - box[0]) * (box[3] - box[1])
    a2 = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    return float(np.max(inter / np.maximum(a1 + a2 - inter, 1e-6)))


def _score_puck_candidate(gray, prev_warp_diff, next_warp_diff, px, py, raw_sc, tag, boxes, rink_mask, kick_uv, is_zoom, x_ft=np.nan, y_ft=np.nan, n_agree: int = 1):
    h, w = gray.shape
    cx, cy = int(round(px)), int(round(py))
    s_res = max(1.0, w / 1280.0)
    r_out = int(round((22 if is_zoom else 14) * s_res))
    r_in = int(round((7 if is_zoom else 6) * s_res))
    if cx < r_out + 2 or cx >= w - r_out - 2 or cy < r_out + 2 or cy >= h - r_out - 2:
        return None
    if kick_uv is not None and len(kick_uv) >= 6:
        idx_c = int(np.argmin(np.abs(kick_uv[:, 0] - px)))
        if py < kick_uv[idx_c, 1] + 8.0 * s_res:
            return None
    in_net_mouth = bool(np.isfinite(x_ft) and np.isfinite(y_ft) and abs(x_ft) >= 85.0 and abs(y_ft) <= 5.5)
    if not in_net_mouth and rink_mask is not None and np.any(rink_mask):
        if rink_mask[min(h - 1, max(0, cy)), min(w - 1, max(0, cx))] == 0:
            return None
    for x1, y1, x2, y2 in boxes:
        bw, bh = x2 - x1, y2 - y1
        if (x1 + 0.16 * bw < px < x2 - 0.16 * bw) and (y1 + 0.04 * bh < py < y2 - 0.12 * bh):
            return None
    m_vals = []
    mr = int(round(6 * s_res))
    if prev_warp_diff is not None:
        m_vals.append(float(np.percentile(prev_warp_diff[max(0, cy - mr) : cy + mr + 1, max(0, cx - mr) : cx + mr + 1], 88)))
    if next_warp_diff is not None:
        m_vals.append(float(np.percentile(next_warp_diff[max(0, cy - mr) : cy + mr + 1, max(0, cx - mr) : cx + mr + 1], 88)))
    mot = max(m_vals) if m_vals else 25.0
    inner = gray[cy - r_in : cy + r_in + 1, cx - r_in : cx + r_in + 1]
    p_dark = float(np.percentile(inner, 8))
    ang = np.linspace(0, 2 * np.pi, 16, endpoint=False)
    rx = np.clip(np.round(cx + r_out * np.cos(ang)).astype(int), 0, w - 1)
    ry = np.clip(np.round(cy + r_out * np.sin(ang)).astype(int), 0, h - 1)
    ring_vals = gray[ry, rx].astype(np.float64)
    white_frac = float(np.mean(ring_vals >= 130.0))
    contrast = float(np.median(ring_vals)) - p_dark
    # Bypass strict dark-dot filter for: net mouth, moving dets, OR multi-model consensus (>=2 agree)
    # Consensus bypass recovers gaps where YOLO hits exist but ice-contrast filter killed them (e.g. 16-60, 650-664)
    hi_conf_moving = (tag in ("ha", "pk", "pb", "v1", "v2", "hu", "dhv") and raw_sc >= 0.28 and mot >= 12.0)
    consensus = int(n_agree) >= 2
    strong_det = raw_sc >= 0.40  # strong single-model hit (gap 16-60 had ha@0.53 filtered by ice contrast)
    if not in_net_mouth and not hi_conf_moving and not consensus and not strong_det:
        if p_dark > 165.0 or contrast < 20.0 or white_frac < 0.30:
            return None
    logo_pen = 1.9 if (mot < 10.0 and not in_net_mouth and not consensus and not strong_det) else (
        0.75 if (mot < 18.0 and not in_net_mouth) else 0.0
    )
    # Data-driven tag weights from Malkin shot-window benchmark: ha highest recall, pb best airborne shot recall
    # v2 = Colab multi-teacher @1280 (prefer when present); pk/v1 = shipped Colab specialist
    tag_w = {"ha": 1.45, "pk": 1.10, "v1": 1.10, "v2": 1.20, "pb": 1.25, "hu": 0.95, "dhv": 1.20}.get(tag, 0.85)
    ice_mul = 1.0 if (white_frac >= 0.55 or hi_conf_moving or in_net_mouth or consensus or strong_det) else 0.55
    det_term = tag_w * raw_sc * ice_mul
    unary = det_term + 0.70 * min(1.0, mot / 28.0) + 0.25 * white_frac - logo_pen
    if consensus:
        unary += 0.25
    return float(unary) if unary > 0.10 else None


def _visible_puck_pixel(gray, px, py, boxes, H, pose, frame_hw):
    """Keep a scored peak only when this frame shows a puck body at or beside it.

    The returned pixel is measured on the current frame. Rink feet are recomputed
    from that pixel. A peak with no visible puck body is not an observation.
    """
    body = PBODY.localize_observation(gray, px, py, boxes=boxes)
    if body is None:
        return None
    u, v = float(body["u"]), float(body["v"])
    x_ft, y_ft = np.nan, np.nan
    if H is not None:
        if pose is not None and RV.first_surface(pose, (u, v))["surface"] == "dasher":
            return None
        pt = RINK.image_to_feet(H, np.array([[u, v]]))[0]
        if not EV._in_rink_bounds(pt[0], pt[1], margin=-0.3):
            return None
        if pose is not None and RV.classify_puck(pose, float(pt[0]), float(pt[1]))["visibility"] == RV.FULL:
            return None
        x_ft, y_ft = float(pt[0]), float(pt[1])
    return u, v, x_ft, y_ft


def _recover_missed_puck_bodies(cand_rows, shot_ks, f_indices, grays, boxes_per_k, h_map, pose_map, frame_hw):
    """Look back and forward from a measured puck and remeasure the missed frame.

    The puck keeps moving when the detector drops a frame. CHI f188 still shows
    the puck, and the specialist peak there scored 0.258, below the 0.28 gate.
    A neighboring observation only chooses where to look. The added pixel is the
    body measured on the missed frame. A frame with no body stays empty.
    A detector score below the 0.28 observation gate is not an anchor and does
    not block that search. ANA@SJS 6382641432112 f812: the in-net puck scored
    0.143, and the first anchor is f816, two processed frames later.
    """
    if not cand_rows or not shot_ks:
        return cand_rows
    frames = [int(f_indices[k]) for k in shot_ks]
    k_of = {int(f_indices[k]): int(k) for k in shot_ks}
    best = {}
    for row in cand_rows:
        frame = int(row["frame"])
        if frame not in best or float(row["unary"]) > float(best[frame]["unary"]):
            best[frame] = row
    pos = {frame: (float(row["px"]), float(row["py"])) for frame, row in best.items()}
    score = {frame: float(row["score"]) for frame, row in best.items()}
    unary = {frame: float(row["unary"]) for frame, row in best.items()}

    def anchored(frame):
        return frame in best and float(score[frame]) >= 0.28

    # ANA f812 is two processed frames before the f816 anchor. A farther miss
    # stays empty: a recovered frame is not an anchor.
    anchor_steps = 2

    def nearest_anchor(i, direction):
        for step in range(1, anchor_steps + 1):
            j = i + direction * step
            if j < 0 or j >= len(frames):
                return None
            if anchored(frames[j]):
                return j
        return None

    def second_anchor(j, direction):
        for step in range(1, anchor_steps + 1):
            k = j + direction * step
            if k < 0 or k >= len(frames):
                return None
            if anchored(frames[k]):
                return k
        return None

    def predict_from_anchor(i, j, direction):
        anchor_f, frame = frames[j], frames[i]
        other = second_anchor(j, direction)
        if other is not None:
            dt = float(anchor_f - frames[other])
            if dt != 0:
                scale = float(frame - anchor_f) / dt
                return (
                    pos[anchor_f][0] + scale * (pos[anchor_f][0] - pos[frames[other]][0]),
                    pos[anchor_f][1] + scale * (pos[anchor_f][1] - pos[frames[other]][1]),
                )
        return pos[anchor_f][0], pos[anchor_f][1]

    # A detection chooses the search center. The added pixel is measured on the
    # missed frame. Recovered frames are not anchors, so a miss cannot chain.
    recovered = []
    for i, frame in enumerate(frames):
        if anchored(frame):
            continue
        prev_j = nearest_anchor(i, -1)
        next_j = nearest_anchor(i, 1)
        if prev_j is not None and next_j is not None:
            prev_f, next_f = frames[prev_j], frames[next_j]
            span = float(next_f - prev_f)
            if span <= 0:
                continue
            alpha = float(frame - prev_f) / span
            u = pos[prev_f][0] + alpha * (pos[next_f][0] - pos[prev_f][0])
            v = pos[prev_f][1] + alpha * (pos[next_f][1] - pos[prev_f][1])
            anchor_score = min(float(score[prev_f]), float(score[next_f]))
            anchor_unary = min(float(unary[prev_f]), float(unary[next_f]))
        elif prev_j is not None:
            prev_f = frames[prev_j]
            u, v = predict_from_anchor(i, prev_j, -1)
            anchor_score = float(score[prev_f])
            anchor_unary = float(unary[prev_f])
        elif next_j is not None:
            next_f = frames[next_j]
            u, v = predict_from_anchor(i, next_j, 1)
            anchor_score = float(score[next_f])
            anchor_unary = float(unary[next_f])
        else:
            continue
        k = k_of[frame]
        h_cur = h_map.get(frame)
        pose = None
        if h_cur is not None:
            pose = (pose_map or {}).get(frame)
            if pose is None:
                pose = RV.pose_for_frame(h_cur, frame_hw)
        body = PBODY.remeasure_predicted_puck(grays[k], u, v, boxes=boxes_per_k[k])
        if body is None:
            continue
        pu, pv = float(body["u"]), float(body["v"])
        if float(np.hypot(pu - u, pv - v)) > PBODY.SNAP_RADIUS_PX:
            continue
        x_ft, y_ft = np.nan, np.nan
        if h_cur is not None:
            if pose is not None and RV.first_surface(pose, (pu, pv))["surface"] == "dasher":
                continue
            pt = RINK.image_to_feet(h_cur, np.array([[pu, pv]]))[0]
            if not EV._in_rink_bounds(pt[0], pt[1], margin=-0.3):
                continue
            if pose is not None and RV.classify_puck(pose, float(pt[0]), float(pt[1]))["visibility"] == RV.FULL:
                continue
            x_ft, y_ft = float(pt[0]), float(pt[1])
        recovered.append({
            "frame": frame, "px": pu, "py": pv, "x_ft": x_ft, "y_ft": y_ft,
            "score": anchor_score,
            "unary": anchor_unary,
            "source": PBODY.BODY_REMEASURE_SOURCE,
        })
    if recovered:
        print(f"PUCK_REMEASURE added={len(recovered)}", flush=True)
    recovered_frames = {int(row["frame"]) for row in recovered}
    kept = [
        row for row in cand_rows
        if not (int(row["frame"]) in recovered_frames and float(row["score"]) < 0.28)
    ]
    return kept + recovered


def _calib_frame_records(f_indices, shots, H_map, res_map, h_method, ba_pose, frame_hw) -> dict:
    """Per-frame calibration state. Pose from BA when that shot solved; otherwise Zhang recovery from H.

    A recovered pose is tagged with its assumptions. It is not a full 3-D calibration.
    """
    shot_of = {}
    for s_idx, (sa, sb) in enumerate(shots):
        for k in range(sa, sb):
            shot_of[k] = s_idx
    cut_frames = {f_indices[sa] for sa, _ in shots[1:]}
    out = {}
    prev_H = None
    for k, f in enumerate(f_indices):
        H = H_map.get(f)
        s_idx = shot_of.get(k, -1)
        pose_src = None
        pose_c = None
        ptz = ba_pose.get(s_idx)
        pose = None
        if H is not None and ptz and ptz.get("pan") and (k - shots[s_idx][0]) < len(ptz["pan"]):
            i = k - shots[s_idx][0]
            pose = RV.pose_from_ptz(ptz["tripod"], ptz["pan"][i], ptz["tilt"][i], ptz["log_f"][i], frame_hw, RINK)
            pose_src, pose_c = pose.source, [round(float(v), 2) for v in pose.C]
        elif H is not None:
            pose = RV.recover_pose_from_homography(np.asarray(H, float), frame_hw)
            if pose is not None:
                pose_src, pose_c = pose.source, [round(float(v), 2) for v in pose.C]
        res = res_map.get(f)
        conf = 0.0
        if H is not None:
            conf = 0.85 if h_method.get(f) == "ba_ptz" else 0.55
            if res is not None and np.isfinite(res):
                conf *= float(np.clip(1.0 - float(res) / 2.5, 0.15, 1.0))
        motion = None
        if H is not None and prev_H is not None:
            h, w = frame_hw
            c0 = RINK.image_to_feet(prev_H, np.array([[0.5 * w, 0.55 * h]]))[0]
            c1 = RINK.image_to_feet(H, np.array([[0.5 * w, 0.55 * h]]))[0]
            if np.isfinite(c0).all() and np.isfinite(c1).all():
                motion = round(float(np.hypot(c1[0] - c0[0], c1[1] - c0[1])), 3)
        landmarks = None
        if ptz:
            landmarks = {
                "n_line_corr": ptz.get("n_line_corr"),
                "n_circle_corr": ptz.get("n_circle_corr"),
                "n_board_corr": ptz.get("n_board_corr"),
            }
        out[str(f)] = {
            "valid": H is not None,
            "method": h_method.get(f, "none"),
            "residual_ft": None if res is None or not np.isfinite(res) else round(float(res), 3),
            "confidence": round(conf, 3),
            "pose_source": pose_src,
            "camera_xyz": pose_c,
            "camera_motion_ft": motion,
            "cut": f in cut_frames,
            "landmarks": landmarks,
            "pan": None if not (pose_src == "ptz_ba" and ptz) else round(float(ptz["pan"][k - shots[s_idx][0]]), 5),
            "tilt": None if not (pose_src == "ptz_ba" and ptz) else round(float(ptz["tilt"][k - shots[s_idx][0]]), 5),
            "focal_px": None if not (pose_src == "ptz_ba" and ptz) else round(float(np.exp(ptz["log_f"][k - shots[s_idx][0]])), 1),
            "pose_assumptions": (
                ["fixed_tripod", "square_pixels", "principal_point_at_centre"]
                if pose_src == "ptz_ba"
                else (["square_pixels", "principal_point_at_centre", "zero_skew", "ice_Z0"] if pose_src else None)
            ),
        }
        if H is not None:
            prev_H = H
    return out


def _poses_for_frames(f_indices, shots, H_map, ba_pose, frame_hw) -> dict:
    """Per-frame camera pose. PTZ-BA when that shot solved; otherwise Zhang recovery from H."""
    shot_of = {}
    for s_idx, (sa, sb) in enumerate(shots):
        for k in range(sa, sb):
            shot_of[k] = s_idx
    out = {}
    for k, f in enumerate(f_indices):
        H = H_map.get(f)
        s_idx = shot_of.get(k, -1)
        ptz = (ba_pose or {}).get(s_idx)
        pose = None
        if H is not None and ptz and ptz.get("pan") and (k - shots[s_idx][0]) < len(ptz["pan"]):
            i = k - shots[s_idx][0]
            try:
                pose = RV.pose_from_ptz(ptz["tripod"], ptz["pan"][i], ptz["tilt"][i], ptz["log_f"][i], frame_hw, RINK)
            except Exception:
                pose = None
        if pose is None and H is not None:
            pose = RV.recover_pose_from_homography(np.asarray(H, float), frame_hw)
        out[int(f)] = pose
    return out


def _write_visibility_artifacts(cache, shots, f_indices, pose_map, frame_hw) -> None:
    """One image occlusion mask and rink visibility grid per camera shot."""
    payload = {}
    summary = {}
    for s_idx, (sa, sb) in enumerate(shots):
        pose = None
        for k in range(sa, min(sb, len(f_indices))):
            pose = pose_map.get(int(f_indices[k]))
            if pose is not None:
                break
        mask = RV.occlusion_mask(pose, frame_hw, stride=16)
        grid = RV.rink_visibility_grid(pose, step_ft=4.0)
        payload[f"mask_{s_idx}"] = mask
        payload[f"grid_{s_idx}"] = np.array(
            [[ {"VISIBLE": 1, "PARTIALLY_OCCLUDED": 2, "FULLY_OCCLUDED": 3}.get(v, 0) for v in row] for row in grid["visibility"]],
            dtype=np.uint8,
        )
        vis = grid["visibility"]
        n = int(np.sum(vis != RV.UNKNOWN))
        summary[str(s_idx)] = {
            "pose": None if pose is None else pose.source,
            "known_cells": n,
            "full_cells": int(np.sum(vis == RV.FULL)),
            "partial_cells": int(np.sum(vis == RV.PARTIAL)),
            "visible_cells": int(np.sum(vis == RV.VISIBLE)),
            "mask_dasher_frac": float(np.mean(mask == 2)),
        }
    np.savez_compressed(cache / "visibility.npz", **payload)
    (cache / "visibility.json").write_text(json.dumps(summary))


def _of_chain_H(
    H0: np.ndarray,
    grays: list,
    k0: int,
    k1: int,
    boxes_per_k: dict,
    frame_hw: tuple[int, int],
) -> np.ndarray | None:
    """Chain adjacent-frame LK OF from k0 → k1 (handles multi-frame zoom gaps; single-step OF fails)."""
    if H0 is None or k0 == k1:
        return H0
    step = 1 if k1 > k0 else -1
    H = H0
    for k in range(k0, k1, step):
        ka, kb = k, k + step
        Hn = RINK.propagate_homography_optical_flow(
            H, grays[ka], grays[kb], exclude_boxes=boxes_per_k.get(ka),
        )
        if Hn is None:
            return None
        H = Hn
    return H if RINK.validate_homography(H, frame_hw) else None


FLOW_FILL_MAX_STEPS = 150  # ~5 s at stride 2 / 60 fps; LK drift past this outruns validate_homography


def _flow_fill_shot(H_map, h_method, res_map, f_indices, sa, sb, grays, boxes_per_k, frame_hw,
                    max_steps: int = FLOW_FILL_MAX_STEPS, propagate=None) -> int:
    """Fill uncalibrated frames of shot [sa, sb) by stepping optical flow forward then backward from the
    nearest calibrated frame. Returns frames filled. A broken step stops that chain until the next anchor."""
    step_fn = propagate or (lambda H, ka, kb: _of_chain_H(H, grays, ka, kb, boxes_per_k, frame_hw))
    n = 0
    for order in (list(range(sa, sb)), list(range(sb - 1, sa - 1, -1))):
        dist = None  # steps since a real (non-flow) calibrated frame
        prev = None
        for k in order:
            f = f_indices[k]
            if H_map.get(f) is not None:
                dist = 0 if h_method.get(f) != "seed_flow" else None
            elif dist is not None and dist < max_steps and prev is not None:
                H_new = step_fn(H_map[f_indices[prev]], prev, k)
                if H_new is None:
                    dist = None
                else:
                    H_map[f] = H_new
                    h_method[f] = "seed_flow"
                    res_map[f] = 2.3
                    dist += 1
                    n += 1
            else:
                dist = None
            prev = k
    return n


# ANA@SJS 6382641432112 shot 0: adjacent solves agree with optical-flow continuation
# within 3.0 ft, then the camera map jumps 11 ft at f902 and 20 ft at f956.
# A solve that disagrees with that continuation past the stable band is a different
# camera. The replacement changes H only. Puck pixels stay the measured pixels.
H_CONT_MAX_FT = 4.0
_H_CONT_PTS = np.array(
    [[320.0, 280.0], [640.0, 360.0], [960.0, 320.0],
     [400.0, 500.0], [800.0, 520.0], [640.0, 396.0]],
    dtype=np.float64,
)


def _homography_disagreement_ft(Ha: np.ndarray | None, Hb: np.ndarray | None) -> float:
    """Median rink-plane separation of fixed image points under two image-to-feet maps."""
    if Ha is None or Hb is None:
        return float("inf")
    pa = RINK.image_to_feet(Ha, _H_CONT_PTS)
    pb = RINK.image_to_feet(Hb, _H_CONT_PTS)
    d = np.hypot(pa[:, 0] - pb[:, 0], pa[:, 1] - pb[:, 1])
    if not np.isfinite(d).all():
        return float("inf")
    return float(np.median(d))


def _replace_discontinuous_homographies(
    H_map, h_method, res_map, f_indices, shots, grays, boxes_per_k, frame_hw,
    max_steps: int = FLOW_FILL_MAX_STEPS, max_disagree_ft: float = H_CONT_MAX_FT,
    propagate=None,
) -> int:
    """Replace a frame H that jumps off the optical-flow continuation of the previous kept H.

    Adjacent broadcast frames are one camera. Ice points cannot jump by the measured
    break. Returns the number of frames replaced or filled.
    """
    step_fn = propagate or (lambda H, ka, kb: _of_chain_H(H, grays, ka, kb, boxes_per_k, frame_hw))
    n = 0
    for sa, sb in shots:
        prev_k = None
        prev_H = None
        steps = 0
        for k in range(sa, sb):
            fidx = int(f_indices[k])
            H = H_map.get(fidx)
            if prev_H is None or steps >= max_steps:
                if H is not None:
                    prev_k, prev_H, steps = k, H, 0
                else:
                    prev_k, prev_H, steps = None, None, 0
                continue
            Hf = step_fn(prev_H, prev_k, k)
            if Hf is None or not RINK.validate_homography(Hf, frame_hw):
                if H is not None:
                    prev_k, prev_H, steps = k, H, 0
                else:
                    prev_k, prev_H, steps = None, None, 0
                continue
            disagree = _homography_disagreement_ft(H, Hf) if H is not None else float("inf")
            if H is None or disagree > max_disagree_ft:
                H_map[fidx] = Hf
                h_method[fidx] = "flow_cont"
                res_map[fidx] = 2.3
                prev_k, prev_H = k, Hf
                steps += 1
                n += 1
            else:
                prev_k, prev_H, steps = k, H, 0
    return n


def _cluster_puck_dets(dets: list[tuple], radius_px: float = 22.0) -> list[tuple]:
    """NMS-style multi-model clustering: merge dets within radius_px, keep max score + consensus count."""
    if not dets:
        return []
    order = sorted(range(len(dets)), key=lambda i: dets[i][2], reverse=True)
    used = [False] * len(dets)
    out: list[tuple] = []
    for i in order:
        if used[i]:
            continue
        px, py, sc, tag = dets[i]
        tags = {tag}
        used[i] = True
        for j in order:
            if used[j]:
                continue
            x2, y2, s2, t2 = dets[j]
            if (x2 - px) ** 2 + (y2 - py) ** 2 <= radius_px ** 2:
                used[j] = True
                tags.add(t2)
                if s2 > sc:
                    px, py, sc, tag = x2, y2, s2, t2
        out.append((px, py, sc, tag, len(tags)))
    return out


def smooth_systems(sys_rows: list[dict], window: int = 15) -> dict[int, dict]:
    """Temporal majority vote on tactical system labels to eliminate frame-to-frame flicker."""
    out: dict[int, dict] = {}
    half = window // 2
    n = len(sys_rows)
    for i, r in enumerate(sys_rows):
        lo, hi = max(0, i - half), min(n, i + half + 1)
        win = [sys_rows[j] for j in range(lo, hi) if sys_rows[j].get("def_system") not in (None, "", "INSUFFICIENT")]
        if not win:
            out[int(r["frame"])] = {}
            continue
        def_s = Counter(x["def_system"] for x in win).most_common(1)[0][0]
        off_c = [x["off_system"] for x in win if x.get("off_system") not in (None, "", "INSUFFICIENT")]
        off_s = Counter(off_c).most_common(1)[0][0] if off_c else ""
        rushes = [x["rush"] for x in win if x.get("rush") not in (None, "", "NONE")]
        rush = Counter(rushes).most_common(1)[0][0] if len(rushes) >= max(3, len(win) // 3) else "NONE"
        strength = Counter(x.get("strength", "") for x in win if x.get("strength")).most_common(1)[0][0]
        out[int(r["frame"])] = {
            "def_system": def_s,
            "off_system": off_s,
            "rush": rush,
            "strength": strength,
        }
    return out


class _ClipFrames:
    """Stride-sampled clip. Grays stay in memory. Color frames are decoded again per pass and dropped."""

    def __init__(self, path: str, start: int, end: int, stride: int, fw: int, fh: int):
        self.path = str(path)
        self.start = int(start)
        self.end = int(end)
        self.stride = max(1, int(stride))
        self.fw = int(fw)
        self.fh = int(fh)
        self.f_indices: list[int] = []
        self.grays: list[np.ndarray] = []
        self.hists: list[np.ndarray] = []
        for _fidx, fr in self._decode():
            self.f_indices.append(_fidx)
            self.grays.append(cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY))
            hs = cv2.cvtColor(cv2.resize(fr, (160, 90)), cv2.COLOR_BGR2HSV)
            hist = cv2.calcHist([hs], [0, 1], None, [16, 16], [0, 180, 0, 256])
            cv2.normalize(hist, hist)
            self.hists.append(hist)

    def _fit(self, fr: np.ndarray) -> np.ndarray:
        if fr.shape[1] != self.fw or fr.shape[0] != self.fh:
            return cv2.resize(fr, (self.fw, self.fh), interpolation=cv2.INTER_AREA)
        return fr

    def _decode(self):
        cap = cv2.VideoCapture(self.path)
        cap.set(cv2.CAP_PROP_POS_FRAMES, self.start)
        for fidx in range(self.start, self.end):
            if (fidx - self.start) % self.stride == 0:
                ok, fr = cap.read()
                if not ok:
                    break
                yield fidx, self._fit(fr)
            elif not cap.grab():
                break
        cap.release()

    def color_frames(self):
        for k, (fidx, fr) in enumerate(self._decode()):
            if k >= len(self.f_indices):
                break
            yield k, fidx, fr

    def batches(self, bs: int):
        buf = []
        for _k, _fidx, fr in self.color_frames():
            buf.append(fr)
            if len(buf) >= bs:
                yield buf
                buf = []
        if buf:
            yield buf

    def frames_at(self, ks):
        want = {int(k) for k in ks}
        if not want:
            return
        for k, _fidx, fr in self.color_frames():
            if k in want:
                yield k, fr


def _mask_centroids(mask: np.ndarray, min_area: int = 400, dilate: int = 5) -> list[tuple[float, float]]:
    """Centroids of connected components in a binary seg mask (image px)."""
    if mask is None:
        return []
    m = (np.asarray(mask) > 0).astype(np.uint8)
    if m.sum() < min_area:
        return []
    if dilate > 1:
        m = cv2.dilate(m, np.ones((dilate, dilate), np.uint8))
    n, _lab, stats, cents = cv2.connectedComponentsWithStats(m, 8)
    return [(float(cents[i][0]), float(cents[i][1])) for i in range(1, n) if stats[i, cv2.CC_STAT_AREA] >= min_area]


def _best_puck_px(dets: list | None) -> tuple[float, float, float] | None:
    """Highest-confidence puck px det, preferring specialist model tags."""
    if not dets:
        return None
    spec = [d for d in dets if len(d) >= 4 and d[3] in ("v2", "pk", "ha")]
    pool = spec or [d for d in dets if len(d) >= 3]
    if not pool:
        return None
    best = max(pool, key=lambda d: d[2])
    return (float(best[0]), float(best[1]), float(best[2])) if best[2] >= 0.15 else None


def _net_region_scoring_team(
    players: list,
    nx: float,
    ny: float,
    home_c,
    away_c,
    L_mid: float,
    amb: float,
    vote_r: float,
) -> str | None:
    """The crease goalie defends the net. The goal belongs to the other team.

    PIT f2084 is a replay with the puck in the net. The only crease goalie is
    HOME, 113 px from the net. Skaters within the old vote radius split 1-1,
    and the emitted goal was assigned to HOME, the defending team.
    """
    import rink_tracker as RT

    defend: str | None = None
    for p in players:
        if int(p.get("role_cid", -1)) != 3:
            continue
        dist = math.hypot(float(p["foot_x_px"]) - nx, float(p["foot_y_px"]) - ny)
        if dist > vote_r:
            continue
        team = RT._lab_team_from_centers(
            float(p["L"]), float(p["a"]), float(p["b_lab"]),
            home_c, away_c, L_mid, amb,
        )
        if team not in ("HOME", "AWAY"):
            continue
        if defend is None:
            defend = team
        elif defend != team:
            return None
    if defend is None:
        return None
    return "AWAY" if defend == "HOME" else "HOME"


def _synthesize_net_region_goals(
    events_df: pd.DataFrame,
    shots: list,
    f_indices: list,
    H_i2f_map: dict,
    seg_cache: dict,
    raw_puck_dets: dict,
    raw_players_per_k: dict,
    home_c,
    away_c,
    L_mid,
    amb,
    fps_in: float,
    fw: float,
    fh: float,
) -> list[dict]:
    """Image-space GOAL synthesis for shots with no homography (replay / alt angles).

    Broadcast replays of a goal often run on camera angles where PTZ-BA and the
    feature homography fallback both fail, so the puck never gets rink coords and
    the goal is invisible to detect_events. The Goal/GoalZone CVFH masks still
    localize the net in image space, and raw puck/player detections still exist —
    so detect the puck entering the net region directly in pixels.

    Conservative gates: shot must be ~fully uncalibrated, net must be confirmed
    by a nearby GoalZone mask, puck must approach from outside and persist near
    the net, and the crease goalie identifies the defending team.
    Emits at most ONE synthesized GOAL (plus a paired SHOT_ATTEMPT) per clip —
    replays can show the same goal twice, and live-detected goals suppress this
    path entirely at the call site.
    """
    if home_c is None or away_c is None or L_mid is None or amb is None:
        return []
    if "event" in events_df.columns and bool((events_df["event"] == "GOAL").any()):
        return []

    R_IN = 0.040 * fw          # ~51px at 1280w: puck center inside net blob
    R_APPROACH = 0.065 * fw    # must have been beyond this (~83px) recently
    VOTE_R = 0.21 * fw         # ~269px: skaters this close to net vote on team
    MAX_NET_GAP_S = 0.6        # net pos valid only near a seg observation
    APPROACH_WINDOW_S = 3.0

    candidates: list[dict] = []
    for s_idx, (sa, sb) in enumerate(shots):
        fidxs = [f_indices[k] for k in range(sa, sb)]
        h_ok = sum(1 for f in fidxs if H_i2f_map.get(f) is not None)
        if h_ok >= max(1, int(0.20 * len(fidxs))):
            continue  # calibrated shot — normal path owns it

        # Net observations on seg frames, confirmed by GoalZone proximity.
        seg_obs: list[tuple[int, list[tuple[float, float]]]] = []
        for k in range(sa, sb):
            sc = seg_cache.get(k)
            if not sc:
                continue
            masks = sc.get("raw_masks") or {}
            gm, zm = masks.get("Goal"), masks.get("GoalZone")
            cents = _mask_centroids(gm, min_area=500)
            if not cents:
                continue
            zcents = _mask_centroids(zm, min_area=300)
            kept = [c for c in cents if any(math.hypot(c[0] - z[0], c[1] - z[1]) < 0.11 * fw for z in zcents)] if zcents else cents
            if kept:
                seg_obs.append((k, kept))
        if len(seg_obs) < 3:
            _fb("net_region_scan", shot=s_idx, len=sb - sa, seg_obs=len(seg_obs), tracks=0, candidates=0, min_puck_net_px=None)
            continue

        # Link centroids across seg frames into per-net tracks (nearest < 0.16*fw).
        tracks: list[list[tuple[int, float, float]]] = []
        link_r = 0.16 * fw
        for k, cents in seg_obs:
            used = set()
            for ti, tr in enumerate(tracks):
                lx, ly = tr[-1][1], tr[-1][2]
                best_i, best_d = -1, link_r
                for i, c in enumerate(cents):
                    if i in used:
                        continue
                    d = math.hypot(c[0] - lx, c[1] - ly)
                    if d < best_d:
                        best_i, best_d, best_c = i, d, c
                if best_i >= 0:
                    tracks[ti].append((k, cents[best_i][0], cents[best_i][1]))
                    used.add(best_i)
            for i, c in enumerate(cents):
                if i not in used:
                    tracks.append([(k, c[0], c[1])])
        tracks = [tr for tr in tracks if len(tr) >= 3]
        if not tracks:
            _fb("net_region_scan", shot=s_idx, len=sb - sa, seg_obs=len(seg_obs), tracks=0, candidates=0, min_puck_net_px=None)
            continue

        shot_min_d = float("inf")
        shot_cands = 0
        # Scan sampled frames; net pos = nearest track obs within MAX_NET_GAP_S.
        for tr in tracks:
            obs = {k: (x, y) for k, x, y in tr}
            obs_ks = sorted(obs)
            hist: list[tuple[float, float]] = []  # (t, dist) for approach check
            entry: dict | None = None
            persisted = False
            for k in range(sa, sb):
                pk = _best_puck_px(raw_puck_dets.get(k))
                if pk is None:
                    continue
                # nearest obs in time
                k_near = min(obs_ks, key=lambda ok: abs(ok - k))
                if abs(f_indices[k] - f_indices[k_near]) / fps_in > MAX_NET_GAP_S:
                    continue
                nx, ny = obs[k_near]
                d = math.hypot(pk[0] - nx, pk[1] - ny)
                shot_min_d = min(shot_min_d, d)
                t = f_indices[k] / fps_in
                if entry is not None:
                    # persistence: still near net on a later det within ~0.8s
                    if t - entry["t"] > 0.8:
                        break
                    if d < 0.075 * fw:
                        persisted = True
                        break
                    continue
                hist.append((t, d))
                hist = [h for h in hist if t - h[0] <= APPROACH_WINDOW_S]
                if d < R_IN:
                    far = [hd for _ht, hd in hist[:-1] if hd > R_APPROACH]
                    if len(hist) >= 3 and far:
                        team = _net_region_scoring_team(
                            raw_players_per_k.get(k, []),
                            nx, ny, home_c, away_c, L_mid, amb, VOTE_R,
                        )
                        if team is None:
                            continue
                        entry = {
                            "t": t, "k": k, "frame": int(f_indices[k]),
                            "net_xy": (nx, ny), "team": team,
                            "approach_d": max(hd for _ht, hd in hist[:-1]) if hist[:-1] else 0.0,
                        }
            if entry is not None and persisted:
                candidates.append({"shot": s_idx, **entry})
                shot_cands += 1
        _fb(
            "net_region_scan", shot=s_idx, len=sb - sa,
            seg_obs=len(seg_obs), tracks=len(tracks),
            candidates=shot_cands,
            min_puck_net_px=None if shot_min_d == float("inf") else round(shot_min_d),
        )

    if not candidates:
        return []
    # Earliest qualifying candidate wins (replays may show the same goal repeatedly).
    best = min(candidates, key=lambda c: c["t"])
    t_goal = best["t"]
    nan = float("nan")
    rows = [
        {
            "frame": int(round((t_goal - 1.2) * fps_in)), "t": round(t_goal - 1.2, 3),
            "event": "SHOT_ATTEMPT", "subtype": "SOG", "team": best["team"],
            "track_id": -1, "x_ft": nan, "y_ft": nan,
            "x_start_ft": nan, "y_start_ft": nan, "x_end_ft": nan, "y_end_ft": nan,
            "meta": "outcome=SOG,synth=net_region_shot",
        },
        {
            "frame": best["frame"], "t": round(t_goal, 3),
            "event": "GOAL", "subtype": "", "team": best["team"],
            "track_id": -1, "x_ft": nan, "y_ft": nan,
            "x_start_ft": nan, "y_start_ft": nan, "x_end_ft": nan, "y_end_ft": nan,
            "meta": (
                f"synth=net_region,shot={best['shot']},"
                f"net_px={best['net_xy'][0]:.0f},{best['net_xy'][1]:.0f},"
                f"approach_px={best['approach_d']:.0f}"
            ),
        },
    ]
    _fb(
        "net_region_goal",
        shot=best["shot"], t=round(t_goal, 2), team=best["team"],
        candidates=len(candidates),
    )
    print(
        f"NET_REGION_GOAL: shot={best['shot']} t={t_goal:.1f}s team={best['team']} "
        f"candidates={len(candidates)} (image-space, uncalibrated)",
        flush=True,
    )
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", default="/tmp/nhl_goal_233.mp4")
    ap.add_argument("--start", type=int, default=120)
    ap.add_argument("--end", type=int, default=520)
    ap.add_argument("--stride", type=int, default=2)
    ap.add_argument("--home", default="NYR")
    ap.add_argument("--away", default="SJS")
    ap.add_argument("--cache-dir", default="/Users/emilyfehr8/CascadeProjects/weights/hockey/runs/nhl_goal_233_v9_cache")
    ap.add_argument("--out", default="/Users/emilyfehr8/CascadeProjects/weights/hockey/runs/nhl_goal_233_custom_cv_v9_actions.mp4")
    ap.add_argument("--out-width", type=int, default=0, help="0 = working width (no upscale). 3840 = 4K")
    ap.add_argument(
        "--work-width",
        type=int,
        default=0,
        help="Decode width. 0 = source. 960 keeps a full highlight in memory on an 8GB machine.",
    )
    ap.add_argument("--reuse-cache", action="store_true")
    ap.add_argument("--retrack-puck", action="store_true")
    ap.add_argument("--skip-render", action="store_true")
    ap.add_argument("--detect-only", action="store_true", help="Exit after saving players.csv, pucks.csv, homographies.npz, meta.json")
    ap.add_argument("--batch-size", type=int, default=16, help="YOLO GPU batch size")
    ap.add_argument(
        "--fast",
        action="store_true",
        help="Speed path: skip COCO person fill, thinner RF/seg cadence, smaller det imgsz (≈2–3× detect)",
    )
    ap.add_argument("--skip-sticks", action="store_true", help="Skip shaft/blade YOLO. Players, puck, and the play log still run.")
    ap.add_argument("--puck-imgsz", type=int, default=0,
                    help="Override puck-model imgsz cap in --fast mode (0 = 640 default). QC raises this: goals need the puck at the crease.")
    ap.add_argument("--player-every", type=int, default=1,
                    help="Detect players on every Nth sampled frame (puck still runs on all). Events interpolate players onto puck frames.")
    ap.add_argument("--scorebug", type=int, default=0, help="Diagnostics only: log scorebug score changes vs detected GOALs (never edits events)")
    ap.add_argument("--puck-crop", type=int, default=0,
                    help="Puck specialist on a tracked NxN native-res window (full frame only to acquire/refresh). 0 = off.")
    ap.add_argument("--dhv", action="store_true",
                    help="Use DeepHockeyVision camera, puck peaks, and person detections. Hidden-puck estimates stay inferred.")
    args = ap.parse_args()
    if not torch.cuda.is_available():
        cv2.setNumThreads(1)

    cache = Path(args.cache_dir)
    cache.mkdir(parents=True, exist_ok=True)

    hc, ac = RM.matchup_colors(args.home, args.away)
    RM.TEAM_COLORS["HOME"] = hc
    RM.TEAM_COLORS["AWAY"] = ac
    team_logos = {"HOME": RM.load_team_logo(args.home), "AWAY": RM.load_team_logo(args.away)}
    team_names = {"HOME": args.home, "AWAY": args.away}

    cap = cv2.VideoCapture(args.video)
    fps_in = cap.get(cv2.CAP_PROP_FPS) or 59.94
    src_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    src_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps_out = fps_in / args.stride
    work_w = int(args.work_width)
    if work_w > 0 and src_w > work_w:
        work_h = int(round(src_h * work_w / src_w))
        work_h -= work_h % 2
        work_h = max(work_h, 2)
    else:
        work_w, work_h = src_w, src_h
    fw, fh = work_w, work_h
    if (fw, fh) != (src_w, src_h):
        print(f"WORK SIZE: {src_w}x{src_h} → {fw}x{fh}", flush=True)

    cap.release()
    clip = _ClipFrames(args.video, args.start, args.end, args.stride, fw, fh)
    f_indices = clip.f_indices
    grays = clip.grays
    N = len(f_indices)
    print(f"FRAMES {N}  gray-resident, color decoded per pass", flush=True)

    cache_ready = (
        args.reuse_cache
        and (cache / "players.csv").exists()
        and (cache / "pucks.csv").exists()
        and (cache / "homographies.npz").exists()
        and (cache / "meta.json").exists()
    )

    if cache_ready:
        pl_df = pd.read_csv(cache / "players.csv")
        pk_df = pd.read_csv(cache / "pucks.csv")
        npz = np.load(cache / "homographies.npz")
        meta_j = json.loads((cache / "meta.json").read_text())
        shots = [tuple(x) for x in meta_j["shots"]]
        H_i2f_map = {int(f): (npz[f"H_{f}"] if f"H_{f}" in npz else None) for f in f_indices}
        res_map = {int(k): v for k, v in meta_j["res_map"].items()}
        ba_pose = {}
        pose_map = _poses_for_frames(f_indices, shots, H_i2f_map, ba_pose, (fh, fw))
        print(f"LOADED CACHE from {cache}")
    else:
        dev = "cuda:0" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
        seg_w = str(WEIGHTS / "yolo_ultralytics/cvfh_segmentation.pt")
        det_w = str(WEIGHTS / "yolo_ultralytics/HockeyAI_model_weight.pt")
        coco_w = str(WEIGHTS / "yolo11m.pt")
        pk_path, pk_imgsz = _resolve_puck_det_weights()
        pk_w = str(pk_path)
        pb_w = WEIGHTS / "trained_kaggle/puck_blade_temporal_v1.pt"
        det_imgsz = 640 if args.fast else 960
        if args.puck_imgsz:
            pk_imgsz = int(args.puck_imgsz)
        elif args.fast:
            # 480p source: 960-wide puck inference was 309 ms/frame vs 147 ms at 640.
            pk_imgsz = min(pk_imgsz, 640)
        seg_every = 6 if args.fast else 4
        rf_every = 8 if args.fast else 4

        cvfh_sp = RINK.make_cvfh_processor(seg_w)
        det_m = _infer_model(det_w, det_imgsz)
        coco_m = None if args.fast else YOLO(coco_w)
        pk_m = _infer_model(pk_w, pk_imgsz)
        pk_crop_m = None
        if args.puck_crop:
            crop_w = Path(pk_w).with_name(f"{Path(pk_w).stem}_c{int(args.puck_crop)}.pt")
            if not crop_w.exists():
                shutil.copyfile(pk_w, crop_w)  # own file => own static-shape OpenVINO export dir
            pk_crop_m = _infer_model(crop_w, int(args.puck_crop))
        pb_m = _infer_model(pb_w, 640 if args.fast else 1280) if pb_w.exists() else None
        print(
            f"PUCK_MODELS: specialist={pk_path.name}@imgsz{pk_imgsz} "
            f"+ HockeyAI(class=puck) + blade_temporal={'on' if pb_m is not None else 'off'}"
        )
        if args.fast:
            print(f"FAST MODE: no COCO, det_imgsz={det_imgsz}, puck_imgsz={pk_imgsz}, seg_every={seg_every}, rf_every={rf_every}")

        cuts = [0]
        hists = clip.hists
        for k in range(1, N):
            hc = float(cv2.compareHist(hists[k - 1], hists[k], cv2.HISTCMP_CORREL))
            mad = float(np.mean(cv2.absdiff(grays[k], grays[k - 1])))
            if hc < 0.80 or mad > 38.0:
                cuts.append(k)
        cuts.append(N)
        raw_shots = [(cuts[i], cuts[i + 1]) for i in range(len(cuts) - 1)]
        # Merge <= 2-frame strobe flashes BEFORE PTZ-BA so homography stays continuous across camera flashes!
        shots = []
        idx_s = 0
        while idx_s < len(raw_shots):
            sa, sb = raw_shots[idx_s]
            while idx_s + 2 < len(raw_shots):
                fa, fb = raw_shots[idx_s + 1]
                na, nb = raw_shots[idx_s + 2]
                if (fb - fa) <= 2 and float(cv2.compareHist(hists[max(0, sb - 1)], hists[na], cv2.HISTCMP_CORREL)) >= 0.72:
                    sb = nb
                    idx_s += 2
                else:
                    break
            shots.append((sa, sb))
            idx_s += 1

        seg_cache, kick_cache, p_boxes_per_k, raw_players_per_k, raw_puck_dets = {}, {}, {}, {}, {}
        next_synthetic_tid = 500
        bs = max(1, int(args.batch_size)) if dev.startswith("cuda") else max(1, min(16 if args.fast else 8, int(args.batch_size)))

        # Color frames are decoded for this pass only, then dropped. Results must not keep orig_img.
        # Players are detected on every `player_every`-th sampled frame; the puck models
        # still run on all of them (puck recall per frame is low, so density matters there).
        pe = max(1, int(args.player_every))
        det_results: list = [None] * N
        seen = 0
        buf_dk: list[int] = []
        buf_dfr: list[np.ndarray] = []

        def _flush_det() -> None:
            nonlocal seen, buf_dk, buf_dfr
            if not buf_dk:
                return
            preds = det_m.predict(
                buf_dfr, classes=[3, 4, 5, 6], conf=0.10,
                imgsz=det_imgsz, device=dev, verbose=False,
            )
            for kk, r in zip(buf_dk, preds):
                r.orig_img = None
                det_results[kk] = r
            seen += len(buf_dk)
            if seen == len(buf_dk) or seen % 200 < bs:
                print(f"DET {seen}/{(N + pe - 1) // pe}", flush=True)
            buf_dk, buf_dfr = [], []

        for k, _fidx, fr in clip.color_frames():
            if k % pe:
                continue
            buf_dk.append(k)
            buf_dfr.append(fr)
            if len(buf_dk) >= bs:
                _flush_det()
        _flush_det()

        pk_eligible_ks: list[int] = []
        _color = clip.color_frames()
        _hold = next(_color, None)

        def _take(k: int):
            nonlocal _hold
            while _hold is not None and _hold[0] < k:
                _hold = next(_color, None)
            if _hold is None or _hold[0] != k:
                raise RuntimeError(f"missing decoded frame {k}")
            return _hold[2]

        det_elig = False
        for s_idx, (sa, sb) in enumerate(shots):
            is_short_shot = (sb - sa) < 8

            for k in range(sa, sb):
                fidx = f_indices[k]
                fr = _take(k)
                t_sec = fidx / fps_in

                # Direct predict (no 2D ByteTrack overhead — rink_tracker.py handles world-space tracking!)
                tr = det_results[k]
                has_b = tr is not None and tr.boxes is not None and len(tr.boxes)
                all_b = tr.boxes.xyxy.cpu().numpy() if has_b else np.zeros((0, 4))
                all_c = tr.boxes.cls.cpu().numpy().astype(int) if has_b else np.zeros((0,), int)
                all_s = tr.boxes.conf.cpu().numpy() if has_b else np.zeros((0,), float)
                all_i = np.array([next_synthetic_tid + j for j in range(len(all_b))], int)
                next_synthetic_tid += len(all_b)

                p_mask = (all_c != 5) & (all_s >= 0.35)
                boxes, clss, ids = all_b[p_mask], all_c[p_mask], all_i[p_mask]

                dets = []
                for box, sc in zip(all_b[all_c == 5], all_s[all_c == 5]):
                    dets.append((float(0.5 * (box[0] + box[2])), float(0.5 * (box[1] + box[3])), float(sc), "ha"))

                if coco_m is not None and not is_short_shot and not args.skip_render and not args.detect_only:
                    med_bh = float(np.median(boxes[:, 3] - boxes[:, 1])) if len(boxes) else 0.0
                    if (0 < len(boxes) < 5) or med_bh > 0.26 * fh:
                        cr = coco_m.predict(fr, classes=[0], conf=0.40, imgsz=640, device=dev, verbose=False)[0]
                        if cr.boxes is not None and len(cr.boxes):
                            extra_b, extra_c, extra_i = [], [], []
                            for cb in cr.boxes.xyxy.cpu().numpy():
                                bh = cb[3] - cb[1]
                                if cb[3] > 0.42 * fh and bh > 0.18 * fh and _iou_max(cb, boxes) < 0.40:
                                    extra_b.append(cb)
                                    extra_c.append(4)
                                    matched_id = None
                                    if k > sa and (k - 1) in raw_players_per_k and raw_players_per_k[k - 1]:
                                        prev_ps = raw_players_per_k[k - 1]
                                        pb_arr = np.array([[p["x1"], p["y1"], p["x2"], p["y2"]] for p in prev_ps])
                                        ious = [_iou_max(cb, pb_arr[j : j + 1]) for j in range(len(prev_ps))]
                                        bj = int(np.argmax(ious))
                                        if ious[bj] > 0.30:
                                            matched_id = prev_ps[bj]["track_id"] - s_idx * 1000
                                    if matched_id is None:
                                        next_synthetic_tid += 1
                                        matched_id = next_synthetic_tid
                                    extra_i.append(matched_id)
                            if extra_b:
                                boxes = np.vstack([boxes, np.array(extra_b)]) if len(boxes) else np.array(extra_b)
                                clss = np.concatenate([clss, np.array(extra_c, int)])
                                ids = np.concatenate([ids, np.array(extra_i, int)])

                p_boxes_per_k[k] = boxes
                prows = []
                for idx_b, ((x1, y1, x2, y2), c, tid) in enumerate(zip(boxes, clss, ids)):
                    others = np.delete(boxes, idx_b, axis=0) if len(boxes) > 1 else np.zeros((0, 4))
                    max_ov = _iou_max(np.array([x1, y1, x2, y2]), others)
                    fx_px = 0.5 * (x1 + x2)
                    fy_px = y2 - 0.04 * (y2 - y1)
                    # Tight inner torso core (avoids white ice edges & shoulder pads)
                    lab = _crop_lab(fr, x1, y1, x2, y2, 0.30, 0.70, 0.22, 0.48)
                    # Shoulders/chest: above goalie leg pads (crease goalie team)
                    lab_up = _crop_lab(fr, x1, y1, x2, y2, 0.25, 0.75, 0.06, 0.30)
                    prows.append({
                        "frame": fidx, "t": t_sec, "track_id": int(tid) + s_idx * 1000, "role_cid": int(c),
                        "shot_idx": int(s_idx),
                        "x1": float(x1), "y1": float(y1), "x2": float(x2), "y2": float(y2),
                        "foot_x_px": float(fx_px), "foot_y_px": float(fy_px),
                        "L": float(lab[0]), "a": float(lab[1]), "b_lab": float(lab[2]),
                        "L_up": float(lab_up[0]), "a_up": float(lab_up[1]), "b_up": float(lab_up[2]),
                        "max_iou": float(max_ov),
                    })
                raw_players_per_k[k] = prows
                raw_puck_dets[k] = dets
                if tr is not None:
                    det_elig = len(boxes) >= 2
                if not is_short_shot and det_elig:
                    pk_eligible_ks.append(k)

                kick_cache[k] = RINK.extract_yellow_kickplate(fr, n_cols=28) if not is_short_shot else np.zeros((0, 2))
                if not is_short_shot and ((k - sa) % seg_every == 0 or k == sa or k == sb - 1):
                    seg_cache[k] = cvfh_sp.process_frame(fr)

        # Batched secondary puck models (Colab specialist + puck_blade_temporal)
        # BUGFIX: was loading puck_blade_temporal but querying classes=[0] (stick_blade, not puck!)
        pk_tag = "v2" if "v2" in pk_path.name else "pk"
        pb_imgsz = 640 if args.fast else 1280
        buf_k: list[int] = []
        buf_fr: list[np.ndarray] = []
        pk_seen = 0

        pb_time = [0.0]
        crop_tracker = PCROP.PuckCropTracker(crop=int(args.puck_crop)) if pk_crop_m is not None else None

        def _pk_dets(model, img, imgsz):
            pr = model.predict(img, classes=[0], conf=0.12, imgsz=imgsz, device=dev, verbose=False)[0]
            pr.orig_img = None
            if pr.boxes is None or not len(pr.boxes):
                return []
            return [(float(0.5 * (b[0] + b[2])), float(0.5 * (b[1] + b[3])), float(c))
                    for b, c in zip(pr.boxes.xyxy.cpu().numpy(), pr.boxes.conf.cpu().numpy())]

        def _flush_puck() -> None:
            nonlocal buf_k, buf_fr, pk_seen
            if not buf_k:
                return
            if crop_tracker is None:
                b_prs = pk_m.predict(buf_fr, classes=[0], conf=0.12, imgsz=pk_imgsz, device=dev, verbose=False)
                for k, pr in zip(buf_k, b_prs):
                    pr.orig_img = None
                    if pr.boxes is not None and len(pr.boxes):
                        for box, sc in zip(pr.boxes.xyxy.cpu().numpy(), pr.boxes.conf.cpu().numpy()):
                            raw_puck_dets[k].append((float(0.5 * (box[0] + box[2])), float(0.5 * (box[1] + box[3])), float(sc), pk_tag))
            else:
                for k, fr_k in zip(buf_k, buf_fr):
                    dets_k, _mode = PCROP.step(
                        crop_tracker, float(f_indices[k]) / fps_in, fr_k,
                        lambda im: _pk_dets(pk_m, im, pk_imgsz),
                        lambda im: _pk_dets(pk_crop_m, im, int(args.puck_crop)),
                    )
                    for x_, y_, sc_ in dets_k:
                        raw_puck_dets[k].append((x_, y_, sc_, pk_tag))
            if pb_m is not None:
                t_pb = time.perf_counter()
                b_pbs = pb_m.predict(buf_fr, classes=[1], conf=0.05, imgsz=pb_imgsz, device=dev, verbose=False)
                pb_time[0] += time.perf_counter() - t_pb
                for k, pr in zip(buf_k, b_pbs):
                    pr.orig_img = None
                    if pr.boxes is not None and len(pr.boxes):
                        for box, sc in zip(pr.boxes.xyxy.cpu().numpy(), pr.boxes.conf.cpu().numpy()):
                            raw_puck_dets[k].append((float(0.5 * (box[0] + box[2])), float(0.5 * (box[1] + box[3])), float(sc), "pb"))
            pk_seen += len(buf_k)
            if pk_seen == len(buf_k) or pk_seen % 200 < bs:
                print(f"PUCK {pk_seen}/{len(pk_eligible_ks)}", flush=True)
            buf_k, buf_fr = [], []

        t_puck0 = time.perf_counter()
        for k, fr in clip.frames_at(pk_eligible_ks):
            buf_k.append(k)
            buf_fr.append(fr)
            if len(buf_k) >= bs:
                _flush_puck()
        _flush_puck()
        print(f"PUCK_TIME total={time.perf_counter() - t_puck0:.1f}s blade_model={pb_time[0]:.1f}s frames={len(pk_eligible_ks)} "
              f"pk_hit={sum(1 for k_ in pk_eligible_ks if any(d_[3] == pk_tag for d_ in raw_puck_dets[k_]))} "
              f"crop={'off' if crop_tracker is None else crop_tracker.stats}", flush=True)

        if args.dhv:
            import dhv_detect as DHV
            dhv_dev = os.environ.get("DEEPHOCKEYVISION_DEVICE") or dev
            dhv_puck = DHV.VisiblePuckDetector(device=dhv_dev)
            dhv_cap = cv2.VideoCapture(args.video)
            dhv_rows = []
            dhv_hit = 0
            t_dhv = time.perf_counter()
            sx = float(fw) / float(src_w)
            sy = float(fh) / float(src_h)
            for k in pk_eligible_ks:
                fidx = int(f_indices[k])
                rec = dhv_puck.detect_stack(DHV.native_puck_stack(dhv_cap, fidx))
                rec["frame"] = fidx
                rec["k"] = int(k)
                dhv_rows.append(rec)
                added = 0
                for peak in rec["peaks"]:
                    if not DHV.visible_puck_observation(peak):
                        continue
                    raw_puck_dets[k].append((float(peak["u"]) * sx, float(peak["v"]) * sy, float(peak["score"]), "dhv"))
                    added += 1
                if added:
                    dhv_hit += 1
            dhv_cap.release()
            (cache / "dhv_puck.json").write_text(json.dumps(dhv_rows, default=str))
            print(
                f"DHV_PUCK frames={len(dhv_rows)} frames_with_peaks={dhv_hit} "
                f"time={time.perf_counter() - t_dhv:.1f}s device={dhv_dev}",
                flush=True,
            )

        # Track-level skater-only team classification in luminance-weighted Lab space [2.2*L, a, b]
        # Fit strictly on isolated skaters (role_cid == 4, excluding goalies & refs!) from live Shot 0
        iso_sk = [p for k in range(N) for p in raw_players_per_k[k] if p["role_cid"] == 4 and p["max_iou"] < 0.08 and p.get("shot_idx", 0) == 0]
        if len(iso_sk) < 20:
            iso_sk = [p for k in range(N) for p in raw_players_per_k[k] if p["role_cid"] == 4 and p["max_iou"] < 0.08]
        sk_pts = np.array([[2.2 * p["L"], p["a"], p["b_lab"]] for p in iso_sk], dtype=np.float32)
        _, _, centers = cv2.kmeans(sk_pts, 2, None, (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.1), 8, cv2.KMEANS_PP_CENTERS)
        home_c, away_c = RT.split_home_away_centers(centers)
        L_mid = 0.5 * (float(home_c[0]) + float(away_c[0])) / 2.2
        L_sep = abs(float(away_c[0]) - float(home_c[0])) / 2.2
        amb = 0.35 * max(L_sep, 1.0)

        track_labs_iso, track_labs_all, track_roles = {}, {}, {}
        for k in range(N):
            for p in raw_players_per_k[k]:
                tid = p["track_id"]
                track_roles.setdefault(tid, []).append(p["role_cid"])
                v = [2.2 * p["L"], p["a"], p["b_lab"]]
                track_labs_all.setdefault(tid, []).append(v)
                if p["max_iou"] < 0.08:
                    track_labs_iso.setdefault(tid, []).append(v)

        track_team = {}
        track_L_med: dict[int, float] = {}
        track_amb: dict[int, bool] = {}
        team_axis = RT.fit_team_lab_axis(sk_pts / np.array([2.2, 1.0, 1.0], dtype=np.float32))
        if team_axis is not None:
            print(f"TEAM LAB AXIS: w={team_axis['w'].tolist()} fisher={team_axis['fisher']:.1f} "
                  f"home={team_axis['home_c'].round(0).tolist()} away={team_axis['away_c'].round(0).tolist()}")
        for tid, labs_all in track_labs_all.items():
            if np.mean([r == 6 for r in track_roles[tid]]) > 0.5:
                track_team[tid] = "REF"
            else:
                med_v = np.median(np.array(track_labs_iso.get(tid) or labs_all, dtype=np.float32), axis=0)
                L_med = float(med_v[0]) / 2.2
                a_med = float(med_v[1])
                track_L_med[tid] = L_med
                if team_axis is not None:
                    s = RT.lab_axis_score(L_med, a_med, float(med_v[2]), team_axis)
                    track_team[tid] = "HOME" if s >= 0.0 else "AWAY"
                    track_amb[tid] = abs(s) < 0.56
                    continue
                # Hard L gate outside mid band; in-band use L+a score (avoid L-weighted Euclidean bias)
                # HOME side of L_mid is dynamic: whiter (home) cluster is usually high-L,
                # but dark-home alternates flip the direction.
                home_is_lighter = float(home_c[0]) > float(away_c[0])
                if L_sep >= 12.0 and abs(L_med - L_mid) >= amb:
                    track_team[tid] = "HOME" if (L_med > L_mid) == home_is_lighter else "AWAY"
                else:
                    a_mid = 0.5 * (float(home_c[1]) + float(away_c[1]))
                    L_score = ((L_med - L_mid) if home_is_lighter else (L_mid - L_med)) / max(amb, 1e-3)
                    if float(home_c[1]) > float(away_c[1]) + 3.0:
                        a_score = (a_med - a_mid) / 8.0
                        track_team[tid] = "HOME" if (L_score + 0.85 * a_score) >= 0.0 else "AWAY"
                    else:
                        track_team[tid] = "HOME" if L_score >= 0.0 else "AWAY"

        # RF-DETR numbers-and-team-v4 as free Lab prior (cls 2=AWAY, 3=HOME). Subsample frames for speed.
        # Persist rf_team so rink_tracker.reclassify_teams_by_lab does not wipe mid-Lab RF wins.
        rf_votes: dict[int, Counter] = {}
        rf_team_by_tid: dict[int, str] = {}
        team_w = WEIGHTS / "rfdetr/numbers-and-team-v4.pt"
        if team_w.exists():
            try:
                from rfdetr import RFDETRNano
                team_m = RFDETRNano(pretrain_weights=str(team_w), resolution=640)
                rf_ks = [k for k in range(0, N, rf_every) if raw_players_per_k.get(k)]
                n_rf = 0
                for k, fr in clip.frames_at(rf_ks):
                    ps = [p for p in raw_players_per_k[k] if p["role_cid"] != 6]
                    if len(ps) < 2:
                        continue
                    boxes = np.array([[p["x1"], p["y1"], p["x2"], p["y2"]] for p in ps], dtype=np.float32)
                    rgb = cv2.cvtColor(fr, cv2.COLOR_BGR2RGB)
                    rd = team_m.predict(rgb, threshold=0.35)
                    xyxy = getattr(rd, "xyxy", None)
                    if xyxy is None or len(xyxy) == 0:
                        continue
                    tb = np.asarray(rd.xyxy, dtype=np.float32)
                    tc = np.asarray(rd.class_id, dtype=int)
                    ts = np.asarray(rd.confidence, dtype=np.float32)
                    # Prefer class_name when present; else DETR 1-index (2=away, 3=home) for this checkpoint
                    cnames = None
                    if getattr(rd, "data", None) is not None and "class_name" in rd.data:
                        cnames = np.asarray(rd.data["class_name"])

                    def _rf_tm(j: int) -> str | None:
                        if cnames is not None:
                            n = str(cnames[j]).lower()
                            if n == "away":
                                return "AWAY"
                            if n == "home":
                                return "HOME"
                            return None
                        cid = int(tc[j])
                        if cid == 2:
                            return "AWAY"
                        if cid == 3:
                            return "HOME"
                        return None

                    for i, p in enumerate(ps):
                        best_j, best_sc, best_tm = -1, 0.0, None
                        for j in range(len(tb)):
                            tm = _rf_tm(j)
                            if tm is None:
                                continue
                            iou = _iou_max(boxes[i], tb[j : j + 1])
                            if iou < 0.35:
                                continue
                            sc = float(iou * ts[j])
                            if sc > best_sc:
                                best_sc, best_j, best_tm = sc, j, tm
                        if best_j >= 0 and best_tm:
                            rf_votes.setdefault(int(p["track_id"]), Counter())[best_tm] += 1
                            n_rf += 1
                # Fuse: RF wins on mid-Lab ambiguity or when RF margin is decisive
                n_flip = 0
                for tid, votes in rf_votes.items():
                    if tid not in track_team or track_team[tid] == "REF":
                        continue
                    tot = sum(votes.values())
                    if tot < 2:
                        continue
                    rf_tm, rf_n = votes.most_common(1)[0]
                    margin = rf_n / tot
                    if margin < 0.60:
                        continue
                    rf_team_by_tid[tid] = rf_tm
                    L_med = track_L_med.get(tid, L_mid)
                    lab_amb = track_amb.get(tid, abs(L_med - L_mid) < amb)
                    if rf_tm != track_team[tid] and (lab_amb or margin >= 0.67):
                        track_team[tid] = rf_tm
                        n_flip += 1
                print(f"RF-DETR TEAM PRIOR: votes_on={n_rf} tracks={len(rf_votes)} priors={len(rf_team_by_tid)} flipped={n_flip}")
            except Exception as e:
                print(f"RF-DETR TEAM PRIOR skipped: {e}")

        for k in range(N):
            for p in raw_players_per_k[k]:
                p["team"] = "REF" if p["role_cid"] == 6 else track_team[p["track_id"]]
                rf_tm = rf_team_by_tid.get(int(p["track_id"]))
                if rf_tm:
                    p["rf_team"] = rf_tm

        # Global Fixed-Tripod PTZ Camera Bundle Adjustment per shot
        H_i2f_map, res_map, rink_mask_per_k = {}, {}, {}
        h_method: dict[int, str] = {}  # fidx -> which stage produced its homography
        ba_meta: dict[int, dict] = {}  # s_idx -> compact PTZ-BA outcome
        ba_pose: dict[int, dict] = {}  # s_idx -> tripod + per-frame pan/tilt/log_f when BA succeeded
        shot0_tripod = None

        def _best_raw_puck_px(k_idx: int):
            dets = raw_puck_dets.get(k_idx, [])
            ha = [d for d in dets if d[3] == "ha" and d[1] > 0.30 * fh]
            if ha:
                b = max(ha, key=lambda d: d[2])
                return (b[0], b[1])
            if dets:
                b = max(dets, key=lambda d: d[2])
                return (b[0], b[1])
            return None

        for s_idx, (sa, sb) in enumerate(shots):
            L_shot = sb - sa
            if L_shot < 8:
                for i in range(L_shot):
                    fidx = f_indices[sa + i]
                    H_i2f_map[fidx] = None
                    res_map[fidx] = None
                continue
            s_grays = grays[sa:sb]
            s_kicks = [kick_cache[k] for k in range(sa, sb)]
            s_boxes = [p_boxes_per_k[k] for k in range(sa, sb)]
            s_masks, s_feats = {}, {}
            last_rm = None
            ema_rm: np.ndarray | None = None  # temporal rink-mask EMA (free, kills seg flicker)
            for i in range(L_shot):
                k = sa + i
                if k in seg_cache:
                    s_masks[i] = seg_cache[k].get("raw_masks") or {}
                    s_feats[i] = seg_cache[k].get("features") or {}
                    if "Rink" in s_masks[i] and np.any(s_masks[i]["Rink"]):
                        raw_m = s_masks[i]["Rink"]
                        m = (raw_m > 0).astype(np.float32) if raw_m.dtype != np.float32 else raw_m.astype(np.float32)
                        ema_rm = m if ema_rm is None else (0.65 * ema_rm + 0.35 * m)
                        last_rm = (ema_rm >= 0.40).astype(np.uint8)
                        # EMA hard-mask into BA + puck gating (kills CVFH flicker)
                        s_masks[i] = dict(s_masks[i])
                        s_masks[i]["Rink"] = last_rm
                elif ema_rm is not None:
                    last_rm = (ema_rm >= 0.40).astype(np.uint8)
                    # decay toward empty so stale zoom masks don't linger forever
                    ema_rm *= 0.92
                rink_mask_per_k[k] = last_rm

            H_init_shot, anchor_pts_t0, init_tripod = None, None, None
            f_bounds = (700.0, 7500.0)

            if s_idx > 0 and sa > 0:
                prev_k = sa - 1
                prev_H = H_i2f_map.get(f_indices[prev_k])
                if prev_H is not None:
                    prev_ps = []
                    for p in raw_players_per_k[prev_k]:
                        pt = RINK.image_to_feet(prev_H, np.array([[p["foot_x_px"], p["foot_y_px"]]]))[0]
                        prev_ps.append(p | {"foot_x_ft": float(pt[0]), "foot_y_ft": float(pt[1])})
                    p_prev_px = _best_raw_puck_px(prev_k)
                    prev_puck_ft = tuple(RINK.image_to_feet(prev_H, np.array([p_prev_px]))[0]) if p_prev_px is not None else None
                    curr_puck_px = _best_raw_puck_px(sa)
                    H_cut = RINK.transfer_homography_across_cut(
                        prev_ps, raw_players_per_k[sa], prev_puck_ft, curr_puck_px, (fh, fw),
                        prev_H=prev_H, curr_raw_masks=s_masks.get(0), curr_kickplate_uv=s_kicks[0],
                    )
                    # Zoom/cut OF fallback when player-match transfer fails (keeps H continuous, not None)
                    if H_cut is None:
                        H_cut = _of_chain_H(prev_H, grays, prev_k, sa, p_boxes_per_k, (fh, fw))
                        if H_cut is not None:
                            print(f"SHOT {s_idx} CUT OF-H: propagated from shot {s_idx - 1}")
                            _fb("cut_of_h", shot=s_idx, len=L_shot)
                    if H_cut is not None:
                        H_init_shot = [H_cut] + [None] * (L_shot - 1)
                        anchor_pts_t0 = []
                        if prev_puck_ft is not None and curr_puck_px is not None:
                            anchor_pts_t0.append((curr_puck_px[0], curr_puck_px[1], prev_puck_ft[0], prev_puck_ft[1]))
                        ref_x = prev_puck_ft[0] if prev_puck_ft else -68.0
                        ref_y = prev_puck_ft[1] if prev_puck_ft else -22.0
                        for team in ("HOME", "AWAY"):
                            pp = sorted([p for p in prev_ps if p.get("team") == team], key=lambda p: np.hypot(p["foot_x_ft"] - ref_x, p["foot_y_ft"] - ref_y))
                            cp = sorted([p for p in raw_players_per_k[sa] if p.get("team") == team], key=lambda p: p["foot_x_px"])
                            pp_sel = sorted(pp[: len(cp)], key=lambda p: p["foot_x_ft"])
                            for a, b in zip(cp, pp_sel):
                                anchor_pts_t0.append((float(a["foot_x_px"]), float(a["foot_y_px"]), float(b["foot_x_ft"]), float(b["foot_y_ft"])))
                        init_tripod = shot0_tripod
                        f_bounds = (2500.0, 18000.0)
                    else:
                        f_bounds = (700.0, 12000.0)
                        _fb("cut_transfer_failed", shot=s_idx, len=L_shot)

            # Same-angle replay path: replay/alternate camera angles often
            # reuse a position seen earlier in the game. When player-match
            # transfer fails, refine recent calibrated priors directly against
            # this shot's line/circle/board masks — the manifold association
            # is geometric, so a wrong-angle prior fails to associate and is
            # rejected by the residual + validate gates.
            if H_init_shot is None and s_idx > 0:
                # Probe up to two frames per shot — edges can be transitional
                probe_idxs = sorted({0, L_shot // 2})
                tried = 0
                for back in range(sa - 1, max(-1, sa - 1800), -1):
                    H_try = H_i2f_map.get(f_indices[back])
                    if H_try is None:
                        continue
                    tried += 1
                    if tried > 12:
                        break
                    H0 = resid = n_man = None
                    for pi in probe_idxs:
                        pref = RINK.refine_homography_from_prior(
                            np.array(H_try, dtype=np.float64),
                            s_masks.get(pi) or {}, (fh, fw),
                            kickplate_uv=s_kicks[pi],
                        )
                        if pref is None:
                            continue
                        H0, resid, n_man = pref
                        if np.isfinite(resid) and resid <= 3.0 and \
                                RINK.validate_homography(H0, (fh, fw)):
                            break
                        H0 = None
                    if H0 is None:
                        continue
                    print(f"SHOT {s_idx} MASK-PRIOR: seeded from frame {back} "
                          f"resid={resid:.2f} n={n_man}")
                    _fb("mask_prior_seed", shot=s_idx, len=L_shot,
                        resid=round(float(resid), 3), n_man=int(n_man))
                    H_init_shot = [H0] + [None] * (L_shot - 1)
                    anchor_pts_t0 = []
                    init_tripod = shot0_tripod
                    f_bounds = (2500.0, 18000.0)
                    break

            H_ba, res_ba, meta = RINK.solve_shot_ptz_bundle_adjustment(
                s_grays, s_kicks, s_masks, s_feats,
                exclude_boxes_list=s_boxes, H_init_list=H_init_shot,
                anchor_pts_t0=anchor_pts_t0, init_tripod=init_tripod, f_bounds=f_bounds,
            )
            print(f"SHOT {s_idx} PTZ-BA: {meta}")
            ba_meta[s_idx] = {k: v for k, v in meta.items() if k not in ("tripod", "pan", "tilt", "log_f")}
            if meta.get("ok") and meta.get("tripod") is not None:
                ba_pose[s_idx] = meta
            if s_idx == 0 and meta.get("ok"):
                shot0_tripod = meta["tripod"]

            for i in range(L_shot):
                fidx = f_indices[sa + i]
                H_i2f_map[fidx] = H_ba[i] if RINK.validate_homography(H_ba[i], (fh, fw)) else None
                if H_i2f_map[fidx] is not None:
                    h_method[fidx] = "ba_ptz" if meta.get("ok") else "rough_seed"
                res_map[fidx] = float(res_ba[i]) if (res_ba[i] is not None and np.isfinite(res_ba[i])) else None

            # Fill any isolated invalid frames inside a calibrated shot by interpolating neighboring valid Hs
            valid_i = [i for i in range(L_shot) if H_i2f_map.get(f_indices[sa + i]) is not None]
            if valid_i and len(valid_i) < L_shot:
                for i in range(L_shot):
                    fidx = f_indices[sa + i]
                    if H_i2f_map.get(fidx) is not None:
                        continue
                    # Nearest left & right calibrated frames in the same shot
                    left = [v for v in valid_i if v < i]
                    right = [v for v in valid_i if v > i]
                    H_fill = None
                    if left and right and (right[0] - left[-1]) <= 12:
                        a, b = left[-1], right[0]
                        w = (i - a) / float(b - a)
                        Ha = H_i2f_map[f_indices[sa + a]]
                        Hb = H_i2f_map[f_indices[sa + b]]
                        Ha = Ha / (Ha[2, 2] if abs(Ha[2, 2]) > 1e-9 else 1.0)
                        Hb = Hb / (Hb[2, 2] if abs(Hb[2, 2]) > 1e-9 else 1.0)
                        cand = (1.0 - w) * Ha + w * Hb
                        if RINK.validate_homography(cand, (fh, fw)):
                            H_fill = cand
                    # Optical-flow chain from nearest calibrated neighbor (adjacent steps only)
                    elif left and (i - left[-1]) <= 24:
                        k_prev = sa + left[-1]
                        k_cur = sa + i
                        H_prev = H_i2f_map[f_indices[k_prev]]
                        H_of = _of_chain_H(H_prev, grays, k_prev, k_cur, p_boxes_per_k, (fh, fw))
                        if H_of is not None:
                            H_fill = H_of
                        elif (i - left[-1]) <= 12:
                            H_fill = H_prev.copy()
                    elif right and (right[0] - i) <= 12:
                        H_fill = H_i2f_map[f_indices[sa + right[0]]].copy()
                    if H_fill is not None:
                        H_i2f_map[fidx] = H_fill
                        h_method[fidx] = "interp"
                        # Synthetic fill marker (>=1.95); excluded from replay med_res
                        res_map[fidx] = 2.0

            # Forward OF chain for any remaining holes (sequential adjacent propagate)
            n_of = 0
            for i in range(1, L_shot):
                fidx = f_indices[sa + i]
                if H_i2f_map.get(fidx) is not None:
                    continue
                prev_f = f_indices[sa + i - 1]
                H_prev = H_i2f_map.get(prev_f)
                if H_prev is None:
                    continue
                H_of = _of_chain_H(H_prev, grays, sa + i - 1, sa + i, p_boxes_per_k, (fh, fw))
                if H_of is not None:
                    H_i2f_map[fidx] = H_of
                    h_method[fidx] = "of_prop"
                    res_map[fidx] = 2.15
                    n_of += 1
            if n_of:
                print(f"SHOT {s_idx} OF-H PROPAGATE: filled {n_of} frames")

            # Per-frame rink-feature fallback for shots where bundle adjustment
            # failed entirely — NHL clips cut to alternate camera angles
            # (reverse-side, goal-line, tactical) that have valid rink views but
            # no transferable player/puck anchors. Independent per-frame solves
            # with prev_H side-disambiguation; residual + validate gates keep
            # bad fits out of puck tracking.
            if not meta.get("ok") or all(h is None for h in H_ba):
                prev_H = None
                for j in range(sa - 1, -1, -1):
                    cand_H = H_i2f_map.get(f_indices[j])
                    if cand_H is not None:
                        prev_H = cand_H
                        break
                n_fb = 0
                n_feat = n_solve = n_res_rej = n_val_rej = 0
                for i in range(L_shot):
                    fidx = f_indices[sa + i]
                    if H_i2f_map.get(fidx) is not None:
                        continue
                    feats_i = s_feats.get(i, {})
                    if not feats_i:
                        continue
                    n_feat += 1
                    rres = RINK.solve_homography_from_features(
                        feats_i, (fh, fw),
                        raw_masks=s_masks.get(i), prev_H=prev_H,
                    )
                    if rres is None:
                        continue
                    n_solve += 1
                    H_cand = np.array(rres["H_image_to_feet"], dtype=np.float64)
                    res_c = float(rres.get("residual_ft", 99.0))
                    if res_c >= 1.5:
                        n_res_rej += 1
                        continue
                    if not RINK.validate_homography(H_cand, (fh, fw)):
                        n_val_rej += 1
                        continue
                    H_i2f_map[fidx] = H_cand
                    h_method[fidx] = "feature_fb"
                    res_map[fidx] = res_c
                    prev_H = H_cand
                    n_fb += 1
                if n_fb or n_feat:
                    print(f"SHOT {s_idx} PER-FRAME FALLBACK: {n_fb}/{L_shot} frames calibrated")
                    _fb(
                        "feature_fb_stats", shot=s_idx, len=L_shot,
                        with_feats=n_feat, solves=n_solve, res_rejected=n_res_rej,
                        val_rejected=n_val_rej, accepted=n_fb,
                    )

            # Seed-and-flow: any calibrated frame in the shot anchors the rest via chained optical flow
            # (pure camera rotation between adjacent frames), instead of the shot staying uncalibrated
            # because one frame lacked rink features.
            n_flow = _flow_fill_shot(H_i2f_map, h_method, res_map, f_indices, sa, sb, grays, p_boxes_per_k, (fh, fw))
            if n_flow:
                print(f"SHOT {s_idx} SEED-FLOW FILL: {n_flow} frames")

        # Bridge short strobe-flash shots (<8 frames) that sit between two calibrated shots
        for s_idx, (sa, sb) in enumerate(shots):
            if (sb - sa) >= 8:
                continue
            prev_H = H_i2f_map.get(f_indices[sa - 1]) if sa > 0 else None
            next_H = H_i2f_map.get(f_indices[sb]) if sb < len(f_indices) else None
            # Prefer OF from previous calibrated frame over raw copy
            H_br = None
            if prev_H is not None and sa > 0:
                H_br = _of_chain_H(prev_H, grays, sa - 1, sa, p_boxes_per_k, (fh, fw))
            if H_br is None:
                H_br = prev_H if prev_H is not None else next_H
            if H_br is not None:
                for i in range(sa, sb):
                    fidx = f_indices[i]
                    if H_i2f_map.get(fidx) is None:
                        if i > sa and H_i2f_map.get(f_indices[i - 1]) is not None:
                            H_step = _of_chain_H(
                                H_i2f_map[f_indices[i - 1]], grays, i - 1, i, p_boxes_per_k, (fh, fw),
                            )
                            cand = H_step if H_step is not None else H_i2f_map[f_indices[i - 1]].copy()
                            H_i2f_map[fidx] = cand if RINK.validate_homography(cand, (fh, fw)) else H_i2f_map[f_indices[i - 1]].copy()
                        else:
                            H_i2f_map[fidx] = H_br.copy()
                        h_method[fidx] = "strobe_bridge"
                        res_map[fidx] = 2.2

        # Per-shot homography provenance: which stage calibrated each frame and
        # how much of the shot still has no H. This is the fallback-usage map.
        for s_idx, (sa, sb) in enumerate(shots):
            methods = Counter(
                h_method.get(f_indices[k], "none") for k in range(sa, sb)
            )
            _fb(
                "shot_h",
                shot=s_idx,
                len=sb - sa,
                ba_ok=bool(ba_meta.get(s_idx, {}).get("ok")),
                ba_reason=ba_meta.get(s_idx, {}).get("reason"),
                frames=dict(methods),
            )

        if args.dhv:
            import dhv_detect as DHV
            dhv_dev = os.environ.get("DEEPHOCKEYVISION_DEVICE") or "cpu"
            solver = DHV.CameraSolver(device=dhv_dev, home=args.home)
            dhv_cam_rows = []
            replaced = 0
            t_cam = time.perf_counter()
            # Keyframe solve, then keep the solved H. Frames between keyframes keep
            # the current pipeline H unless the keyframe solve is accepted.
            key_ks = []
            for sa, sb in shots:
                if sb - sa < 8:
                    continue
                for k in range(sa, sb):
                    if (k - sa) % max(1, seg_every) == 0 or k == sa or k == sb - 1:
                        key_ks.append(k)
            solved = {}
            shot_start = {sa for sa, sb in shots if sb - sa >= 8}
            for k, fr in clip.frames_at(key_ks):
                if k in shot_start:
                    solver._prev = None
                rec = solver.solve(fr)
                rec["frame"] = int(f_indices[k])
                rec["k"] = int(k)
                dhv_cam_rows.append({kk: rec[kk] for kk in rec if kk != "H_image_to_rink_inches"})
                if rec["accepted"] and rec["H_image_to_feet"] is not None:
                    H = np.asarray(rec["H_image_to_feet"], dtype=np.float64)
                    if RINK.validate_homography(H, (fh, fw)):
                        solved[k] = H
            for sa, sb in shots:
                solver._prev = None
                last_k, last_H = None, None
                for k in range(sa, sb):
                    fidx = int(f_indices[k])
                    if k in solved:
                        H_i2f_map[fidx] = solved[k]
                        h_method[fidx] = "dhv_camera"
                        replaced += 1
                        last_k, last_H = k, solved[k]
                        continue
                    if last_H is None:
                        continue
                    H_step = _of_chain_H(last_H, grays, last_k, k, p_boxes_per_k, (fh, fw))
                    if H_step is not None and RINK.validate_homography(H_step, (fh, fw)):
                        H_i2f_map[fidx] = H_step
                        h_method[fidx] = "dhv_camera_flow"
                        replaced += 1
                        last_k, last_H = k, H_step
            (cache / "dhv_camera.json").write_text(json.dumps(dhv_cam_rows, default=str))
            print(
                f"DHV_CAMERA keyframes={len(dhv_cam_rows)} accepted={sum(1 for r in dhv_cam_rows if r.get('accepted'))} "
                f"replaced={replaced} time={time.perf_counter() - t_cam:.1f}s device={dhv_dev}",
                flush=True,
            )

            person = DHV.PersonDetector(device=dhv_dev)
            crops = DHV.CropModels(device=dhv_dev)
            ground = DHV.GroundPointDetector(device=dhv_dev)
            dhv_people_rows = []
            added_people = 0
            refined_feet = 0
            t_people = time.perf_counter()
            for k, fr in clip.frames_at(list(range(N))):
                people = crops.annotate(fr, person.detect(fr))
                H = H_i2f_map.get(int(f_indices[k]))
                if H is not None and people:
                    refined = ground.refine(fr, people, H)
                    fh_i, fw_i = fr.shape[:2]
                    for person_row, point in zip(people, refined):
                        uv = [float(point.get("u_model", point["u"])), float(point.get("v_model", point["v"]))]
                        sigma = point.get("sigma_px") or [1e9, 1e9]
                        person_row["ground_sigma_px"] = [float(sigma[0]), float(sigma[1])]
                        # CHI f184 ground points landed on ice below the skates.
                        # #25 current foot was on the skate and the DHV point was not.
                        # Keep the measured ground point on the person row only.
                        if (
                            0.0 <= uv[0] < fw_i and 0.0 <= uv[1] < fh_i
                            and max(float(sigma[0]), float(sigma[1])) <= 20.0
                        ):
                            person_row["ground_uv"] = uv
                            person_row["ground_state"] = "DIRECT_OBSERVATION"
                        else:
                            person_row["ground_state"] = "UNLOCALIZABLE"
                existing = raw_players_per_k.get(k) or []
                exist_boxes = np.array([[p["x1"], p["y1"], p["x2"], p["y2"]] for p in existing], dtype=np.float64) if existing else np.zeros((0, 4))
                for person_row in people:
                    if person_row["role"] == "not_on_ice":
                        continue
                    box = np.asarray(person_row["bbox"], dtype=np.float64)
                    match = None
                    if len(exist_boxes):
                        ious = [_iou_max(box, exist_boxes[j:j + 1]) for j in range(len(exist_boxes))]
                        j = int(np.argmax(ious))
                        if ious[j] >= 0.30:
                            match = existing[j]
                    if match is not None:
                        match["dhv_role"] = person_row["role"]
                        if person_row.get("number") is not None:
                            match["jersey_number"] = int(person_row["number"])
                    elif match is None:
                        role_cid = 6 if person_row["role"] == "ref" else 4
                        fx = 0.5 * (box[0] + box[2])
                        fy = float(box[3] - 0.04 * (box[3] - box[1]))
                        lab = _crop_lab(fr, box[0], box[1], box[2], box[3], 0.30, 0.70, 0.22, 0.48)
                        if role_cid == 6:
                            team = "REF"
                        else:
                            d_home = float(np.linalg.norm(np.array([2.2 * lab[0], lab[1], lab[2]]) - home_c))
                            d_away = float(np.linalg.norm(np.array([2.2 * lab[0], lab[1], lab[2]]) - away_c))
                            team = "HOME" if d_home <= d_away else "AWAY"
                        shot_idx = next((si for si, (sa, sb) in enumerate(shots) if sa <= k < sb), 0)
                        raw_players_per_k.setdefault(k, []).append({
                            "frame": int(f_indices[k]), "t": float(f_indices[k]) / fps_in,
                            "track_id": int(next_synthetic_tid), "role_cid": role_cid,
                            "shot_idx": int(shot_idx), "team": team,
                            "x1": float(box[0]), "y1": float(box[1]), "x2": float(box[2]), "y2": float(box[3]),
                            "foot_x_px": fx, "foot_y_px": fy,
                            "L": float(lab[0]), "a": float(lab[1]), "b_lab": float(lab[2]),
                            "L_up": float(lab[0]), "a_up": float(lab[1]), "b_up": float(lab[2]),
                            "max_iou": 0.0, "dhv_role": person_row["role"],
                            "jersey_number": person_row.get("number"),
                        })
                        next_synthetic_tid += 1
                        added_people += 1
                        new_box = np.array([[box[0], box[1], box[2], box[3]]], dtype=np.float64)
                        prev_boxes = p_boxes_per_k.get(k)
                        if prev_boxes is None or len(prev_boxes) == 0:
                            p_boxes_per_k[k] = new_box
                        else:
                            p_boxes_per_k[k] = np.vstack([np.asarray(prev_boxes, dtype=np.float64), new_box])
                kept_dets = []
                for det in raw_puck_dets.get(k, []):
                    if det[3] != "dhv":
                        kept_dets.append(det)
                        continue
                    inside_player = False
                    for person_row in people:
                        if person_row["role"] == "not_on_ice":
                            continue
                        x1, y1, x2, y2 = person_row["bbox"]
                        bw, bh = x2 - x1, y2 - y1
                        if (x1 + 0.16 * bw < det[0] < x2 - 0.16 * bw) and (y1 + 0.04 * bh < det[1] < y2 - 0.12 * bh):
                            inside_player = True
                            break
                    if not inside_player:
                        kept_dets.append(det)
                raw_puck_dets[k] = kept_dets
                dhv_people_rows.append({"frame": int(f_indices[k]), "people": people})
            (cache / "dhv_players.json").write_text(json.dumps(dhv_people_rows, default=str))
            print(
                f"DHV_PLAYERS frames={len(dhv_people_rows)} added={added_people} refined_feet={refined_feet} "
                f"time={time.perf_counter() - t_people:.1f}s",
                flush=True,
            )

        n_cont = _replace_discontinuous_homographies(
            H_i2f_map, h_method, res_map, f_indices, shots, grays, p_boxes_per_k, (fh, fw),
        )
        if n_cont:
            print(f"H_CONTINUITY replaced={n_cont}", flush=True)
            _fb("h_continuity", replaced=int(n_cont))

        pose_map = _poses_for_frames(f_indices, shots, H_i2f_map, ba_pose, (fh, fw))

        # Viterbi puck tracker
        puck_dfs = []
        for s_idx, (sa, sb) in enumerate(shots):
            # First-principles zoom: FOV width from H (TV zoom shows ~40-55ft; wide ~90-120ft).
            # Fallback to shot-index heuristic only when no H exists.
            fov_ft = []
            for k in range(sa, sb):
                H_k = H_i2f_map.get(f_indices[k])
                if H_k is None:
                    continue
                try:
                    corners = RINK.image_to_feet(H_k, np.array([[0.0, 0.55 * fh], [fw - 1.0, 0.55 * fh]], dtype=np.float64))
                    fov_ft.append(float(abs(corners[1, 0] - corners[0, 0])))
                except Exception:
                    pass
            med_fov = float(np.median(fov_ft)) if fov_ft else (45.0 if s_idx > 0 else 95.0)
            is_zoom = med_fov < 62.0
            prev_diff_map, next_diff_map = {}, {}
            for k in range(sa, sb):
                H_cur = H_i2f_map.get(f_indices[k])
                if H_cur is None:
                    continue
                H_cur_inv = np.linalg.inv(H_cur)
                if k > sa and H_i2f_map.get(f_indices[k - 1]) is not None:
                    H_p2c = H_cur_inv @ H_i2f_map[f_indices[k - 1]]
                    wp = cv2.warpPerspective(grays[k - 1], H_p2c, (fw, fh), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
                    prev_diff_map[k] = cv2.absdiff(grays[k], wp)
                if k < sb - 1 and H_i2f_map.get(f_indices[k + 1]) is not None:
                    H_n2c = H_cur_inv @ H_i2f_map[f_indices[k + 1]]
                    wn = cv2.warpPerspective(grays[k + 1], H_n2c, (fw, fh), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
                    next_diff_map[k] = cv2.absdiff(grays[k], wn)

            cand_rows = []
            pose_cache: dict[int, object] = {}
            shot_fidx = [f_indices[k] for k in range(sa, sb)]
            # Scale NMS radius with FOV (tighter on zoom where puck is larger in px)
            nms_r = 28.0 if is_zoom else 22.0
            for k in range(sa, sb):
                fidx = f_indices[k]
                H_cur = H_i2f_map.get(fidx)
                for px, py, sc, tag, n_agree in _cluster_puck_dets(raw_puck_dets.get(k, []), radius_px=nms_r):
                    x_ft, y_ft = np.nan, np.nan
                    if H_cur is not None:
                        if fidx not in pose_cache:
                            pose_cache[fidx] = (pose_map or {}).get(fidx) or RV.pose_for_frame(H_cur, (fh, fw))
                        pose_px = pose_cache[fidx]
                        if pose_px is not None and RV.first_surface(pose_px, (px, py))["surface"] == "dasher":
                            continue  # pixel is the opaque board, not the ice; do not map it through the ice homography
                        pt = RINK.image_to_feet(H_cur, np.array([[px, py]]))[0]
                        if not EV._in_rink_bounds(pt[0], pt[1], margin=-0.3):
                            continue
                        if pose_px is not None and RV.classify_puck(pose_px, float(pt[0]), float(pt[1]))["visibility"] == RV.FULL:
                            continue  # mapped ice point is behind the dasher; the pixel is not a visible puck
                        x_ft, y_ft = float(pt[0]), float(pt[1])
                    u_sc = _score_puck_candidate(
                        grays[k], prev_diff_map.get(k), next_diff_map.get(k),
                        px, py, sc, tag, p_boxes_per_k[k], rink_mask_per_k.get(k), kick_cache.get(k), is_zoom,
                        x_ft=x_ft, y_ft=y_ft, n_agree=n_agree,
                    )
                    if u_sc is None:
                        continue
                    seen = _visible_puck_pixel(
                        grays[k], px, py, p_boxes_per_k[k], H_cur,
                        pose_cache.get(fidx) if H_cur is not None else None, (fh, fw),
                    )
                    if seen is None:
                        continue
                    px, py, x_ft, y_ft = seen
                    if n_agree >= 2:
                        u_sc += 0.40 * (n_agree - 1)
                        sc = min(0.99, sc + 0.18 * (n_agree - 1))
                    cand_rows.append({"frame": fidx, "px": px, "py": py, "x_ft": x_ft, "y_ft": y_ft, "score": sc, "unary": u_sc, "source": "detection"})

            cand_rows = _recover_missed_puck_bodies(
                cand_rows, list(range(sa, sb)), f_indices, grays, p_boxes_per_k, H_i2f_map, pose_map, (fh, fw),
            )
            puck_dfs.append(RM.track_puck_viterbi(pd.DataFrame(cand_rows), shot_fidx, H_i2f_map, fps=fps_out))

        pk_df = pd.concat(puck_dfs, ignore_index=True) if puck_dfs else pd.DataFrame(columns=["frame", "px", "py", "x_ft", "y_ft", "score"])
        pk_df["t"] = pk_df["frame"].astype(float) / fps_in

        player_rows = []
        for k in range(N):
            fidx = f_indices[k]
            H_cur = H_i2f_map.get(fidx)
            kick_uv = kick_cache.get(k)
            for p in raw_players_per_k[k]:
                # Drop fans/bench players above far yellow kickplate
                if kick_uv is not None and len(kick_uv) >= 6:
                    idx_c = int(np.argmin(np.abs(kick_uv[:, 0] - p["foot_x_px"])))
                    if p["foot_y_px"] < kick_uv[idx_c, 1] - 6.0:
                        continue
                fx_ft, fy_ft = np.nan, np.nan
                if H_cur is not None:
                    pt = RINK.image_to_feet(H_cur, np.array([[p["foot_x_px"], p["foot_y_px"]]]))[0]
                    if abs(pt[0]) <= 99.5 and abs(pt[1]) <= 42.2:
                        fx_ft, fy_ft = float(pt[0]), float(pt[1])
                    else:
                        # Strictly drop off-ice detections (bench, stands, glass reflections)
                        continue
                player_rows.append(p | {"foot_x_ft": fx_ft, "foot_y_ft": fy_ft})

        # Detections use per-frame synthetic IDs (predict-only, no ByteTrack), so a pre-filter by track length
        # would delete everything. Identity + flicker rejection is handled by the rink-space tracker below.
        pl_df = RM.smooth_players_df(pd.DataFrame(player_rows), min_track_len=1, max_gap_frames=0)
        for idx, r in pl_df.iterrows():
            tid = int(r["track_id"])
            pl_df.at[idx, "team"] = "REF" if int(r["role_cid"]) == 6 else track_team.get(tid, str(r["team"]))
            H_cur = H_i2f_map.get(int(r["frame"]))
            if H_cur is not None and np.isfinite(r["foot_x_px"]) and np.isfinite(r["foot_y_px"]):
                pt = RINK.image_to_feet(H_cur, np.array([[r["foot_x_px"], r["foot_y_px"]]]))[0]
                if abs(pt[0]) <= 104 and abs(pt[1]) <= 46:
                    pl_df.at[idx, "foot_x_ft"] = float(pt[0])
                    pl_df.at[idx, "foot_y_ft"] = float(pt[1])
            else:
                pl_df.at[idx, "foot_x_ft"] = np.nan
                pl_df.at[idx, "foot_y_ft"] = np.nan

        pl_df.to_csv(cache / "players.csv", index=False)
        if len(pk_df):
            if "t" not in pk_df.columns:
                pk_df["t"] = pk_df["frame"].astype(float) / fps_in
            pk_df = EV.sanitize_puck_tracks(pk_df, pl_df)
        pk_df.to_csv(cache / "pucks.csv", index=False)
        np.savez(cache / "homographies.npz", **{f"H_{f}": H for f, H in H_i2f_map.items() if H is not None})
        n_cal = sum(1 for f in f_indices if H_i2f_map.get(f) is not None)
        print(f"CALIB_STATS frames={len(f_indices)} calibrated={n_cal} pct={100.0 * n_cal / max(len(f_indices), 1):.1f} "
              f"methods={dict(Counter(h_method.get(f, 'none') for f in f_indices))}", flush=True)
        calib_frames = _calib_frame_records(
            f_indices, shots, H_i2f_map, res_map, h_method, ba_pose, (fh, fw),
        )
        (cache / "meta.json").write_text(json.dumps({
            "shots": shots, "res_map": {str(k): v for k, v in res_map.items()},
            "h_method": {str(f): h_method.get(f, "none") for f in f_indices},
            "calib": {"frames": len(f_indices), "calibrated": n_cal},
            "calib_frames": calib_frames,
        }))
        _write_visibility_artifacts(cache, shots, f_indices, pose_map, (fh, fw))

    # Ensure timestamp column on pucks
    if "t" not in pk_df.columns:
        pk_df["t"] = pk_df["frame"].astype(float) / fps_in

    # Optional fast 1280px puck re-track on calibrated frames (reuses players, homographies & sticks!)
    if args.retrack_puck and cache_ready:
        # torch/YOLO imported at module scope — local re-import causes UnboundLocalError on fresh (non-cache) runs
        dev = "cuda:0" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
        # Pareto-optimal 3-model ensemble (4th model hockey_unified_v1 measured: +0 accuracy, +1.8x latency)
        # Colab specialist: puck_det_v2 if present else puck_det_v1 (checksum-matched to puck-and-shaft-v1 release)
        pk_path, pk_imgsz = _resolve_puck_det_weights()
        pk_tag = "v2" if "v2" in pk_path.name else "pk"
        m_ha = YOLO(str(WEIGHTS / "yolo_ultralytics/HockeyAI_model_weight.pt"))
        m_pk = YOLO(str(pk_path))
        pb_path = WEIGHTS / "trained_kaggle/puck_blade_temporal_v1.pt"
        m_pb = YOLO(str(pb_path)) if pb_path.exists() else None
        print(
            f"PUCK_MODELS: specialist={pk_path.name}@imgsz{pk_imgsz} "
            f"+ HockeyAI(class=puck) + blade_temporal={'on' if m_pb is not None else 'off'}"
        )
        c_w = 1280.0 if (len(pl_df) and float(pl_df["x2"].max()) <= 1285.0 and fw > 1285) else float(fw)
        c_h = round(fh * (c_w / fw)) if c_w != float(fw) else float(fh)
        sx_h, sy_h = c_w / fw, c_h / fh  # maps video pixels -> H_i2f space
        grays_rt = grays
        puck_dfs_rt = []
        for s_idx, (sa, sb) in enumerate(shots):
            if (sb - sa) < 8:
                continue
            cal_ks = [k for k in range(sa, sb) if H_i2f_map.get(f_indices[k]) is not None]
            if len(cal_ks) < 4:
                continue
            # Camera-compensated frame diffs in video pixel space
            S_v2h = np.diag([sx_h, sy_h, 1.0])
            S_h2v = np.diag([1.0 / sx_h, 1.0 / sy_h, 1.0])
            prev_diff_m, next_diff_m = {}, {}
            for k in cal_ks:
                H_cur_v = H_i2f_map[f_indices[k]] @ S_v2h
                H_cur_v_inv = np.linalg.inv(H_cur_v)
                if k > sa and H_i2f_map.get(f_indices[k - 1]) is not None:
                    H_p2c = H_cur_v_inv @ (H_i2f_map[f_indices[k - 1]] @ S_v2h)
                    wp = cv2.warpPerspective(grays_rt[k - 1], H_p2c, (fw, fh), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
                    prev_diff_m[k] = cv2.absdiff(grays_rt[k], wp)
                if k < sb - 1 and H_i2f_map.get(f_indices[k + 1]) is not None:
                    H_n2c = H_cur_v_inv @ (H_i2f_map[f_indices[k + 1]] @ S_v2h)
                    wn = cv2.warpPerspective(grays_rt[k + 1], H_n2c, (fw, fh), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
                    next_diff_m[k] = cv2.absdiff(grays_rt[k], wn)
            cand_rows_rt = []
            for k, fr in clip.frames_at(cal_ks):
                fidx = f_indices[k]
                H_cur = H_i2f_map[fidx]
                pf_k = pl_df[pl_df["frame"] == fidx]
                p_boxes_v = [[r.x1 / sx_h, r.y1 / sy_h, r.x2 / sx_h, r.y2 / sy_h] for _, r in pf_k.iterrows()]
                r_ha = m_ha.predict(fr, imgsz=1280, conf=0.10, classes=[5], device=dev, verbose=False)[0]
                r_pk = m_pk.predict(fr, imgsz=pk_imgsz, conf=0.12, device=dev, verbose=False)[0]
                model_pairs = [("ha", r_ha), (pk_tag, r_pk)]
                if m_pb is not None:
                    # Lower conf (0.05) for pb: measured best airborne-shot recall; weak dets rescued by consensus + Viterbi
                    r_pb = m_pb.predict(fr, imgsz=1280, conf=0.05, classes=[1], device=dev, verbose=False)[0]
                    model_pairs.append(("pb", r_pb))
                dets_k = []
                for tag, rr in model_pairs:
                    if rr.boxes is not None and len(rr.boxes):
                        for xy, cf in zip(rr.boxes.xyxy.cpu().numpy(), rr.boxes.conf.cpu().numpy()):
                            dets_k.append((0.5 * float(xy[0] + xy[2]), 0.5 * float(xy[1] + xy[3]), float(cf), tag))
                # Cross-model NMS: one candidate per physical location, with consensus count
                for px_v, py_v, sc, tag, n_agree in _cluster_puck_dets(dets_k, radius_px=22.0):
                    px_h, py_h = px_v * sx_h, py_v * sy_h
                    pt = RINK.image_to_feet(H_cur, np.array([[px_h, py_h]]))[0]
                    if not EV._in_rink_bounds(pt[0], pt[1], margin=-0.3):
                        continue
                    x_ft, y_ft = float(pt[0]), float(pt[1])
                    u_sc = _score_puck_candidate(
                        grays_rt[k], prev_diff_m.get(k), next_diff_m.get(k),
                        px_v, py_v, sc, tag, p_boxes_v, None, None, s_idx > 0,
                        x_ft=x_ft, y_ft=y_ft, n_agree=n_agree,
                    )
                    if u_sc is None:
                        continue
                    seen = _visible_puck_pixel(
                        grays_rt[k], px_v, py_v, p_boxes_v, H_cur @ S_v2h,
                        None, (fh, fw),
                    )
                    if seen is None:
                        continue
                    px_v, py_v, _x_seen, _y_seen = seen
                    px_h, py_h = px_v * sx_h, py_v * sy_h
                    pt = RINK.image_to_feet(H_cur, np.array([[px_h, py_h]]))[0]
                    if not EV._in_rink_bounds(pt[0], pt[1], margin=-0.3):
                        continue
                    x_ft, y_ft = float(pt[0]), float(pt[1])
                    if n_agree >= 2:
                        u_sc += 0.40 * (n_agree - 1)
                        sc = min(0.99, sc + 0.18 * (n_agree - 1))
                    cand_rows_rt.append({"frame": fidx, "px": px_h, "py": py_h, "x_ft": x_ft, "y_ft": y_ft, "score": sc, "unary": u_sc, "source": "detection"})
            shot_fidx = [f_indices[k] for k in cal_ks]
            puck_dfs_rt.append(RM.track_puck_viterbi(pd.DataFrame(cand_rows_rt), shot_fidx, H_i2f_map, fps=fps_out))
        if puck_dfs_rt:
            pk_df = pd.concat(puck_dfs_rt, ignore_index=True)
            pk_df["t"] = pk_df["frame"].astype(float) / fps_in
            pk_df = EV.sanitize_puck_tracks(pk_df, pl_df)
            pk_df.to_csv(cache / "pucks.csv", index=False)
            print(f"RETRACKED 1280px PUCK: {pk_df['frame'].nunique()} frames saved to {cache / 'pucks.csv'}")

    # Blade-occlusion refine ASAP (before events): use cached sticks when available.
    sticks_cache = cache / "sticks.json"
    sticks_by_frame: dict[int, list[dict]] = {}
    if sticks_cache.exists():
        sticks_by_frame = {int(k): v for k, v in json.loads(sticks_cache.read_text()).items()}
        print(f"LOADED STICKS CACHE: {sum(len(v) for v in sticks_by_frame.values())} detections across {len(sticks_by_frame)} frames")
    if sticks_by_frame and len(pk_df) and H_i2f_map:
        # Stick box_n is normalized to the player-cache pixel space (usually 1280).
        c_w = 1280.0 if (len(pl_df) and float(pl_df["x2"].max()) <= 1285.0) else float(fw)
        c_h = round(fh * (c_w / fw)) if c_w != float(fw) else float(fh)
        pk_before = len(pk_df)
        pk_df = RM.refine_puck_with_blade_occlusion(
            pk_df, sticks_by_frame, H_i2f_map,
            players_df=pl_df if len(pl_df) else None,
            frame_wh=(int(c_w), int(c_h)),
            fps=float(fps_in),
        )
        if "t" not in pk_df.columns:
            pk_df["t"] = pk_df["frame"].astype(float) / fps_in
        pk_df = EV.sanitize_puck_tracks(pk_df, pl_df if len(pl_df) else None)
        if len(pk_df) != pk_before:
            pk_df.to_csv(cache / "pucks.csv", index=False)
            _fb("blade_refine", stage="pre_track", before=pk_before, after=len(pk_df))

    if args.detect_only:
        _dump_fallbacks(cache)
        print(f"DETECT_ONLY_DONE: {cache}")
        return

    # Filter out off-ice players & run camera-invariant Rink-Space Team-Locked Tracker + Global Stitcher
    # (eliminates 2D pixel ByteTrack glitches, pan-induced ID resets, and cross-team ID swaps!)
    if len(pl_df):
        # Pre-tracker Lab re-lock (fixes cache reuse + polluted majority-vote jersey sides)
        before = pl_df["team"].value_counts().to_dict() if "team" in pl_df.columns else {}
        pl_df = RT.reclassify_teams_by_lab(pl_df)
        after = pl_df["team"].value_counts().to_dict() if "team" in pl_df.columns else {}
        if before != after:
            print(f"LAB PRECLASS: {before} -> {after}")
            _fb("lab_preclass", before=before, after=after)
            if not cache_ready:
                pl_df.to_csv(cache / "players.csv", index=False)
        on_ice = pl_df["foot_x_ft"].abs().le(99.5) & pl_df["foot_y_ft"].abs().le(42.2)
        pl_ice = pl_df[on_ice].copy()
        if len(pl_ice):
            pl_df = RT.track_players_rink_space(
                pl_ice, H_i2f_map=H_i2f_map,
                max_miss_sec=1.0, stitch_max_gap_sec=8.0, min_track_frames=8, max_bridge_frames=8,
            )
            print(f"RINK-SPACE TRACKER: {pl_df['track_id'].nunique()} stable tracks (zero cross-team swaps)")
            if int(args.player_every) > 1 and len(pl_df):
                n0 = len(pl_df)
                pl_df = EV._densify_players(pl_df, {int(f): float(f) / fps_in for f in f_indices})
                print(f"PLAYER_DENSIFY: every={args.player_every} rows {n0} -> {len(pl_df)}", flush=True)
            # Persist POST-tracking identities (players.csv stays pre-tracking for cache reuse)
            pl_df.to_csv(cache / "players_tracked.csv", index=False)

    # Continuous Puck Belief — physics modes fill YOLO blackouts before events
    if len(pk_df) and H_i2f_map:
        c_w = 1280.0 if (len(pl_df) and float(pl_df["x2"].max()) <= 1285.0) else float(fw)
        c_h = round(fh * (c_w / fw)) if c_w != float(fw) else float(fh)
        pk_before = len(pk_df)
        pk_df = _apply_continuous_puck_belief(
            pk_df, pl_df, sticks_by_frame, H_i2f_map,
            frame_wh=(int(c_w), int(c_h)), fps=float(fps_in),
            res_map=res_map,
        )
        # Light sanitize: keep belief fills (score=0.60) but still kill true teleports
        pk_df = EV.sanitize_puck_tracks(pk_df, pl_df if len(pl_df) else None)
        if len(pk_df):
            pk_df, board_hyps = PBORD.annotate_board_track(
                pk_df, H_i2f_map, (fh, fw), players=pl_df if len(pl_df) else None, fps=float(fps_in),
                poses=pose_map,
            )
            (cache / "puck_hypotheses.json").write_text(json.dumps(board_hyps))
            print(f"BOARD_TRACK states={pk_df['vis_state'].value_counts().to_dict()} hyp_frames={len(board_hyps)}", flush=True)
        if len(pk_df) != pk_before or "puck_mode" in pk_df.columns or "vis_state" in pk_df.columns:
            pk_df.to_csv(cache / "pucks.csv", index=False)

    # Run audited micro-event detector on live main-broadcast play (suppress true close-up replay).
    # GT failure (CHI@FLA clip1): shot0=preroll (0 events), shot1 live OZ FOV=53.5ft was killed by
    # med_fov<58 + break — emptied the play-log despite a tracked GOAL in shot1.
    ev_parts = []
    live_f_set: set[int] = set()
    live_has_goal = False
    for s_idx, (sa, sb) in enumerate(shots):
        if (sb - sa) <= 2:
            continue
        sf_s = {
            f for f in f_indices[sa:sb]
            if H_i2f_map.get(f) is not None and (res_map.get(f) is None or (np.isfinite(res_map[f]) and res_map[f] <= 2.8))
        }
        fov_ft = []
        res_vals = []
        for f in sf_s:
            H_k = H_i2f_map.get(f)
            if H_k is None:
                continue
            try:
                corners = RINK.image_to_feet(
                    H_k, np.array([[0.0, 0.55 * fh], [fw - 1.0, 0.55 * fh]], dtype=np.float64)
                )
                fov_ft.append(float(abs(corners[1, 0] - corners[0, 0])))
            except Exception:
                pass
            rv = res_map.get(f)
            if rv is not None and np.isfinite(rv) and float(rv) < 1.95:
                res_vals.append(float(rv))
        med_fov = float(np.median(fov_ft)) if fov_ft else 999.0
        med_res = float(np.median(res_vals)) if res_vals else 0.0
        cov = len(sf_s) / max(sb - sa, 1)
        # Close-up celebration/replay only — OZ broadcast zoom often sits ~50–56ft (still live).
        is_replay = (
            (s_idx > 0 and med_fov < 42.0)
            or (s_idx > 0 and med_res > 1.85 and med_fov < 72.0)
            or (s_idx > 0 and cov < 0.35)
            or (s_idx > 0 and (sb - sa) < 20 and med_fov < 55.0)
        )
        if is_replay:
            print(f"REPLAY SUPPRESS shot={s_idx} fov={med_fov:.1f}ft res={med_res:.2f} cov={cov:.2f}")
            _fb("replay_suppress", shot=s_idx, len=sb - sa, fov_ft=round(med_fov, 1), res=round(med_res, 2), cov=round(cov, 2))
            # Stop only after the GOAL was seen (post-goal celebration/replay
            # boundary). Routine live events (zone entries, passes) do NOT
            # mean the play is over — NHL clips cut to uncalibrated alternate
            # angles mid-play, and bailing here was the GOAL_MISS root cause.
            if live_has_goal:
                break
            continue
        if len(sf_s) >= 6:
            live_f_set.update(sf_s)
            agx_seg = EV.infer_segment_attack_nets(pl_df, [set(sf_s)])[0]
            ev_seg = EV.detect_events(
                pl_df[pl_df["frame"].isin(sf_s)],
                pk_df[pk_df["frame"].isin(sf_s)],
                attack_gx_override=agx_seg,
            )
            if len(ev_seg):
                ev_parts.append(ev_seg)
                if (ev_seg["event"] == "GOAL").any():
                    live_has_goal = True
        elif live_has_goal:
            # Uncalibrated cut after the goal ⇒ celebration/replay boundary
            break
    events_df = pd.concat(ev_parts, ignore_index=True).sort_values(["t", "frame"]).reset_index(drop=True) if ev_parts else pd.DataFrame()
    # Live-segment splits can drop mid-clip goals (replay FOV / preroll). Full-window detect wins when richer.
    if len(pl_df) and len(pk_df):
        ev_full = EV.detect_events(pl_df, pk_df)
        if len(ev_full) > len(events_df):
            print(
                f"EVENTS_FULL_FALLBACK: live={len(events_df)} → full={len(ev_full)}",
                flush=True,
            )
            _fb("events_full_fallback", live=len(events_df), full=len(ev_full))
            events_df = ev_full
    # Image-space net goal synthesis for fully-uncalibrated shots (replay/alt angles)
    try:
        _has_goal = "event" in events_df.columns and bool((events_df["event"] == "GOAL").any())
        if not _has_goal and len(pl_df) and len(pk_df):
            _net_rows = _synthesize_net_region_goals(
                events_df, shots, f_indices, H_i2f_map, seg_cache,
                raw_puck_dets, raw_players_per_k,
                locals().get("home_c"), locals().get("away_c"),
                locals().get("L_mid"), locals().get("amb"),
                fps_in, float(fw), float(fh),
            )
            if _net_rows:
                events_df = pd.concat(
                    [events_df, pd.DataFrame(_net_rows)], ignore_index=True,
                ).sort_values(["t", "frame"]).reset_index(drop=True)
                print(f"NET_REGION_GOAL_ADDED: events={len(events_df)}", flush=True)
    except Exception as _e:
        print(f"NET_REGION_GOAL_SKIPPED: {_e}", flush=True)
    # Scorebug is an answer key for QC only; detections must come from the video itself.
    if args.scorebug:
        try:
            sb_rows = SB.read_series(args.video, args.start, args.end, args.home, args.away)
            sb_changes = SB.score_changes(sb_rows)
            det_goals = [(round(float(r.t), 1), r.team) for r in events_df.itertuples() if r.event == "GOAL"] if len(events_df) else []
            print(f"SCOREBUG_TRUTH: changes={[(round(c['t_change'], 1), c['team'], c['score']) for c in sb_changes]} "
                  f"detected_goals={det_goals}", flush=True)
        except Exception as _e:
            print(f"SCOREBUG_SKIPPED: {_e}", flush=True)
    # Optional: pin QC-audited events.csv only when PASS/ZONE/GOAL set still matches live detect
    keep_ev = cache / "events.csv"
    if args.reuse_cache and keep_ev.exists() and keep_ev.stat().st_size > 40:
        try:
            ev_keep = pd.read_csv(keep_ev)
            key_evs = {"PASS_COMPLETE", "ROYAL_ROAD_PASS", "LOW_TO_HIGH_PASS", "HIGH_TO_LOW_PASS",
                       "BREAKOUT_PASS", "D_TO_D_PASS", "STRETCH_PASS", "DROP_PASS", "BOARD_PASS",
                       "ZONE_ENTRY", "ZONE_EXIT", "GOAL"}
            def _sig(df):
                if df is None or not len(df) or "event" not in df.columns:
                    return tuple()
                sub = df[df["event"].isin(key_evs)]
                return tuple(sorted(zip(sub["event"].astype(str), sub.get("subtype", pd.Series([""] * len(sub))).astype(str))))
            keep_ok = (
                len(ev_keep) >= len(events_df)
                and (ev_keep.get("event") == "GOAL").any() if "event" in ev_keep.columns else False
            )
            if keep_ok and _sig(ev_keep) == _sig(events_df):
                print(f"KEEP_EVENTS: using cached events.csv ({len(ev_keep)} rows)", flush=True)
                events_df = ev_keep
            elif keep_ok and _sig(ev_keep) != _sig(events_df):
                print(
                    f"KEEP_EVENTS_SKIP: live PASS/ZONE set differs (keep={len(ev_keep)} live={len(events_df)})",
                    flush=True,
                )
        except Exception:
            pass
    events_df = EV.annotate_contested_exits(events_df)
    events_df.to_csv(cache / "events.csv", index=False)
    print(f"MICRO-EVENTS DETECTED ({len(events_df)}):")
    if len(events_df):
        print(events_df.to_string(index=False))

    analytics = EV.compute_clip_analytics(
        pl_df, pk_df, events_df, fps=fps_in, home_team=args.home, away_team=args.away
    )
    (cache / "analytics.json").write_text(json.dumps(analytics, indent=2))
    print("CLIP ANALYTICS:")
    for tm in ("AWAY", "HOME"):
        a = analytics["teams"][tm]
        print(
            f"  {a['label']:>4} ({tm}): xG={a['xG']:.2f} ({a['xg_share_pct']:.0f}%, {a['xg_per_shot']:.3f}/FF) | "
            f"Shots={a['shots']} (FF={a['fenwick']} [{a['sog']}SOG/{a['shots_wide']}W], Blk={a['shots_blocked']}, HD={a['hd_shots']}/MD={a['md_shots']}/LD={a['ld_shots']}) | "
            f"Goals={a['goals']} | Pass={a['passes_completed']} ({a['pass_completion_pct']:.0f}%, avg {a['avg_pass_len_ft']:.0f}ft, RR={a['royal_road_passes']}) | "
            f"Exits={a['zone_exits_carry']}C/{a['zone_exits_clear']}Clr | Poss={a['possession_s']:.1f}s (OZ={a['oz_time_s']:.1f}s) | Gap={a['avg_entry_gap_ft']}ft"
        )

    try:
        import goalie_analytics as GA  # noqa: PLC0415

        g_stats = GA.compute_goalie_features(
            pl_df, pk_df, events_df, fps=float(fps_in),
            attack_gx=EV._infer_attack_nets(pl_df),
        )
        (cache / "goalie_stats.json").write_text(json.dumps(g_stats, indent=2))
        for tm in ("AWAY", "HOME"):
            gt = g_stats["teams"].get(tm, {})
            print(
                f"  G goalie {tm}: faced={gt.get('shots_faced')} GA={gt.get('goals_against')} "
                f"depth={gt.get('avg_crease_depth_ft')}ft lat={gt.get('avg_lateral_to_shot_ft')}ft "
                f"scr/sh={gt.get('avg_screens_per_shot')} skate={gt.get('total_skate_ft')}ft ppt={gt.get('post_to_post_moves')}",
                flush=True,
            )
    except Exception as e:
        print(f"GOALIE_STATS_SKIPPED: {e}", flush=True)

    # Play-log / CI path: events + analytics (+ refined puck) — skip stick redetect / overlay encode.
    if args.skip_render:
        _dump_fallbacks(cache)
        print(f"SKIP_RENDER_DONE: events={len(events_df)} → {cache}", flush=True)
        return

    # Run stick shaft/blade detection when not already loaded from cache
    shaft_w = WEIGHTS / "yolo_ultralytics/stick_shaft_seg_v1.pt"
    blade_w = WEIGHTS / "yolo_ultralytics/stick_det_v3.pt"
    if args.skip_sticks:
        print("STICKS SKIPPED: full-game path", flush=True)
    elif not sticks_by_frame and shaft_w.exists() and blade_w.exists():
        sticks_cache = cache / "sticks.json"
        dev = "cuda:0" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
        m_shaft = YOLO(str(shaft_w))
        m_blade = YOLO(str(blade_w))
        sticks_by_frame: dict[int, list[dict]] = {}
        # Scale factor between current video (fw, fh) and cached players space
        c_w = 1280.0 if (cache_ready and len(pl_df) and float(pl_df["x2"].max()) <= 1285.0 and fw > 1285) else float(fw)
        c_h = round(fh * (c_w / fw)) if c_w != float(fw) else float(fh)
        sx_p, sy_p = fw / c_w, fh / c_h
        cal_ks = [k for k, fidx in enumerate(f_indices) if H_i2f_map.get(fidx) is not None]
        bs_s = max(1, min(8, int(args.batch_size))) if dev.startswith("cuda") else max(1, min(4, int(args.batch_size)))
        stick_imgsz = 640 if args.fast else 1280
        stick_buf: list[tuple[int, np.ndarray]] = []

        def _flush_sticks(b_pairs: list[tuple[int, np.ndarray]]) -> None:
            if not b_pairs:
                return
            b_frs = [fr for _, fr in b_pairs]
            b_rs = m_shaft.predict(b_frs, imgsz=stick_imgsz, conf=0.20, device=dev, verbose=False)
            b_rb = m_blade.predict(b_frs, imgsz=stick_imgsz, conf=0.20, device=dev, verbose=False)
            for (fidx, _), rs, rb in zip(b_pairs, b_rs, b_rb):
                H_i2f = H_i2f_map[fidx]
                pf = pl_df[pl_df["frame"] == fidx]
                p_centers = [
                    (0.5 * (float(pr["x1"]) + float(pr["x2"])) * sx_p, float(pr["y2"]) * sy_p, str(pr.get("team", "UNK")))
                    for _, pr in pf.iterrows()
                ]

                def _assign_team(px_v: float, py_v: float) -> str | None:
                    pt_ft = RINK.image_to_feet(H_i2f, np.array([[px_v / sx_p, py_v / sy_p]]))[0]
                    if abs(pt_ft[0]) > 99.5 or abs(pt_ft[1]) > 42.2:
                        return None
                    best_d, best_t = 1e9, "UNK"
                    for cx_p, cy_p, tm in p_centers:
                        d_p = math.hypot(px_v - cx_p, py_v - cy_p)
                        if d_p < best_d:
                            best_d, best_t = d_p, tm
                    return best_t if best_d <= 0.14 * fw else None

                items: list[dict] = []
                if rs.masks is not None and rs.boxes is not None:
                    for poly_xy, cf in zip(rs.masks.xy, rs.boxes.conf.cpu().numpy()):
                        if len(poly_xy) < 3:
                            continue
                        bi = int(np.argmax(poly_xy[:, 1]))
                        tm = _assign_team(float(poly_xy[bi, 0]), float(poly_xy[bi, 1]))
                        if tm is None:
                            continue
                        pts_norm = [[round(float(x) / fw, 5), round(float(y) / fh, 5)] for x, y in poly_xy[::2]]
                        items.append({"kind": "shaft", "team": tm, "score": round(float(cf), 3), "poly_n": pts_norm})

                if rb.boxes is not None and len(rb.boxes):
                    for xyxy, cf in zip(rb.boxes.xyxy.cpu().numpy(), rb.boxes.conf.cpu().numpy()):
                        bx1, by1, bx2, by2 = [float(v) for v in xyxy]
                        tm = _assign_team(0.5 * (bx1 + bx2), by2)
                        if tm is None:
                            continue
                        items.append({
                            "kind": "blade", "team": tm, "score": round(float(cf), 3),
                            "box_n": [round(bx1 / fw, 5), round(by1 / fh, 5), round(bx2 / fw, 5), round(by2 / fh, 5)],
                        })
                if items:
                    sticks_by_frame[int(fidx)] = items

        for k, fr in clip.frames_at(cal_ks):
            stick_buf.append((f_indices[k], fr))
            if len(stick_buf) >= bs_s:
                _flush_sticks(stick_buf)
                stick_buf = []
        _flush_sticks(stick_buf)
        sticks_cache.write_text(json.dumps({str(k): v for k, v in sticks_by_frame.items()}))
        print(f"STICKS DETECTED: {sum(len(v) for v in sticks_by_frame.values())} shaft/blade dets across {len(sticks_by_frame)} frames")
        # Fresh sticks → blade refine + continuous belief, then refresh events
        if len(pk_df) and H_i2f_map:
            pk_before = len(pk_df)
            pk_df = RM.refine_puck_with_blade_occlusion(
                pk_df, sticks_by_frame, H_i2f_map,
                players_df=pl_df if len(pl_df) else None,
                frame_wh=(int(fw), int(fh)),
                fps=float(fps_in),
            )
            if "t" not in pk_df.columns:
                pk_df["t"] = pk_df["frame"].astype(float) / fps_in
            pk_df = _apply_continuous_puck_belief(
                pk_df, pl_df, sticks_by_frame, H_i2f_map,
                frame_wh=(int(fw), int(fh)), fps=float(fps_in),
                res_map=res_map,
            )
            pk_df = EV.sanitize_puck_tracks(pk_df, pl_df if len(pl_df) else None)
            if len(pk_df):
                pk_df, board_hyps = PBORD.annotate_board_track(
                    pk_df, H_i2f_map, (fh, fw), players=pl_df if len(pl_df) else None, fps=float(fps_in),
                    poses=pose_map,
                )
                (cache / "puck_hypotheses.json").write_text(json.dumps(board_hyps))
            if len(pk_df) != pk_before or "puck_mode" in pk_df.columns or "vis_state" in pk_df.columns:
                pk_df.to_csv(cache / "pucks.csv", index=False)
                _fb("blade_refine", stage="post_sticks", before=pk_before, after=len(pk_df))
                if not (args.reuse_cache and (cache / "events.csv").exists() and (cache / "events.csv").stat().st_size > 40):
                    if len(pl_df) and len(pk_df):
                        events_df = EV.annotate_contested_exits(EV.detect_events(pl_df, pk_df))
                        events_df.to_csv(cache / "events.csv", index=False)
    elif not sticks_by_frame:
        missing = shaft_w.name if not shaft_w.exists() else blade_w.name
        print(f"STICKS SKIPPED: missing {missing}", flush=True)
        _fb("sticks_skipped", missing=missing)

    # Temporal stick smoothing: bridge 1-2 frame shaft/blade dropouts using attached player (dx, dy) motion
    if sticks_by_frame and len(pl_df):
        cw_s = 1280.0 if (float(pl_df["x2"].max()) <= 1285.0 and fw > 1285) else float(fw)
        ch_s = round(fh * (cw_s / fw)) if cw_s != float(fw) else float(fh)
        pl_by_f_n: dict[int, dict[int, tuple[float, float, str]]] = {}
        for _, pr in pl_df.iterrows():
            pl_by_f_n.setdefault(int(pr["frame"]), {})[int(pr["track_id"])] = (
                float(pr["foot_x_px"]) / cw_s,
                float(pr["foot_y_px"]) / ch_s,
                str(pr.get("team", "UNK")),
            )
        last_seen: dict[tuple[int, str], tuple[int, dict, float, float]] = {}  # (tid, kind) -> (idx_k, item, fx_n, fy_n)
        for k_i, fidx in enumerate(f_indices):
            if H_i2f_map.get(fidx) is None:
                last_seen.clear()
                continue
            p_cur = pl_by_f_n.get(int(fidx), {})
            cur_items = list(sticks_by_frame.get(int(fidx), []))
            seen_keys: set[tuple[int, str]] = set()
            for it in cur_items:
                if it["kind"] == "shaft" and it.get("poly_n"):
                    pt = max(it["poly_n"], key=lambda p: p[1])
                    sx_n, sy_n = pt[0], pt[1]
                elif it["kind"] == "blade" and it.get("box_n"):
                    bx1, by1, bx2, by2 = it["box_n"]
                    sx_n, sy_n = 0.5 * (bx1 + bx2), by2
                else:
                    continue
                best_tid, best_d = -1, 0.14
                for tid_p, (fx_n, fy_n, _) in p_cur.items():
                    d_n = math.hypot(sx_n - fx_n, sy_n - fy_n)
                    if d_n < best_d:
                        best_d, best_tid = d_n, tid_p
                if best_tid >= 0:
                    seen_keys.add((best_tid, it["kind"]))
                    fx_n, fy_n, _ = p_cur[best_tid]
                    last_seen[(best_tid, it["kind"])] = (k_i, it, fx_n, fy_n)
            # Bridge 1..2 frame dropouts by shifting previous stick by the player's foot delta (dx, dy)
            for (tid_p, knd), (prev_k, prev_it, pfx, pfy) in list(last_seen.items()):
                gap_k = k_i - prev_k
                if (tid_p, knd) in seen_keys or gap_k <= 0 or gap_k > 2:
                    continue
                if tid_p not in p_cur:
                    continue
                cfx, cfy, ctm = p_cur[tid_p]
                dx_n, dy_n = cfx - pfx, cfy - pfy
                if knd == "shaft" and prev_it.get("poly_n"):
                    cur_items.append({
                        "kind": "shaft", "team": ctm, "score": prev_it["score"],
                        "poly_n": [[round(p[0] + dx_n, 5), round(p[1] + dy_n, 5)] for p in prev_it["poly_n"]],
                    })
                elif knd == "blade" and prev_it.get("box_n"):
                    bx1, by1, bx2, by2 = prev_it["box_n"]
                    cur_items.append({
                        "kind": "blade", "team": ctm, "score": prev_it["score"],
                        "box_n": [round(bx1 + dx_n, 5), round(by1 + dy_n, 5), round(bx2 + dx_n, 5), round(by2 + dy_n, 5)],
                    })
            if cur_items:
                sticks_by_frame[int(fidx)] = cur_items

    # Run tactical systems detector + temporal smoothing
    sys_rows = []
    for fidx in f_indices:
        pf = pl_df[pl_df["frame"] == fidx]
        pkf = pk_df[pk_df["frame"] == fidx]
        p_xy = None
        if len(pkf):
            p0 = pkf.sort_values("score", ascending=False).iloc[0]
            if np.isfinite(p0.get("x_ft", np.nan)) and np.isfinite(p0.get("y_ft", np.nan)):
                p_xy = (float(p0["x_ft"]), float(p0["y_ft"]))
        sys_rows.append({"frame": int(fidx), **SYS.classify_frame_system(pf, p_xy)})
    pd.DataFrame(sys_rows).to_csv(cache / "systems.csv", index=False)
    sys_by_frame = smooth_systems(sys_rows, window=15)

    n_cal = sum(1 for f in f_indices if H_i2f_map.get(f) is not None)
    print(f"CALIBRATED: {n_cal}/{N} ({100 * n_cal / N:.1f}%) | VITERBI PUCK: {pk_df['frame'].nunique()}/{N} ({100 * pk_df['frame'].nunique() / N:.1f}%)")

    # Native source size by default. 4K upscale is opt-in and does not add tracking accuracy.
    out_w = int(args.out_width) if int(args.out_width) > 0 else fw
    out_h = int(round(fh * (out_w / fw)))
    out_h += out_h % 2
    # Match cached coordinate space if re-rendering onto a higher-res 1080p source
    cache_w = 1280.0 if (cache_ready and len(pl_df) and float(pl_df["x2"].max()) <= 1285.0 and fw > 1285) else float(fw)
    cache_h = round(fh * (cache_w / fw)) if cache_w != float(fw) else float(fh)
    sx_out, sy_out = out_w / cache_w, out_h / cache_h

    # Pre-scale player & puck pixel coordinates for native 4K overlay rendering
    pl_4k = pl_df.copy()
    if (sx_out != 1.0 or sy_out != 1.0) and len(pl_4k):
        for col in ("x1", "x2", "foot_x_px"):
            if col in pl_4k:
                pl_4k[col] = pl_4k[col] * sx_out
        for col in ("y1", "y2", "foot_y_px"):
            if col in pl_4k:
                pl_4k[col] = pl_4k[col] * sy_out
    pk_4k = pk_df.copy()
    if (sx_out != 1.0 or sy_out != 1.0) and len(pk_4k):
        pk_4k["px"] = pk_4k["px"] * sx_out
        pk_4k["py"] = pk_4k["py"] * sy_out
    S_up = np.diag([sx_out, sy_out, 1.0])

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    tmp_out = str(Path(args.out).with_suffix(".tmp.mp4"))
    mpix = (out_w * out_h) / 1e6
    bv = "6M" if mpix < 1.3 else ("10M" if mpix < 2.6 else "22M")
    # videotoolbox is macOS-only. GitHub-hosted runners encode with libx264.
    venc = ["-c:v", "h264_videotoolbox"] if sys.platform == "darwin" else ["-c:v", "libx264", "-preset", "veryfast"]
    ff_cmd = [
        "ffmpeg", "-y",
        "-f", "rawvideo", "-vcodec", "rawvideo", "-pix_fmt", "bgr24",
        "-s", f"{out_w}x{out_h}", "-r", f"{fps_out:.4f}", "-i", "-",
        "-ss", f"{args.start / fps_in:.3f}", "-t", f"{(args.end - args.start) / fps_in:.3f}", "-i", args.video,
        "-map", "0:v:0", "-map", "1:a:0?", "-shortest",
        *venc, "-b:v", bv, "-maxrate", bv, "-bufsize", bv,
        "-profile:v", "high", "-pix_fmt", "yuv420p", "-tag:v", "avc1",
        "-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart", tmp_out,
    ]
    proc = subprocess.Popen(ff_cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    state = RM.RenderState()
    last_sys = None
    cut_frames = {f_indices[a] for a, _ in shots[1:]}
    empty_pl = pl_4k.iloc[0:0]
    pl_by = {int(f): g for f, g in pl_4k.groupby("frame")} if len(pl_4k) else {}
    pk_by = {int(f): g for f, g in pk_4k.groupby("frame")} if len(pk_4k) else {}

    for _k, fidx, fr in clip.color_frames():
        if fidx in cut_frames:
            state = RM.RenderState()
            last_sys = None
        info = sys_by_frame.get(fidx)
        if info:
            last_sys = info
        fr_out = cv2.resize(fr, (out_w, out_h), interpolation=cv2.INTER_LINEAR) if (out_w != fw) else fr
        H_i2f = H_i2f_map.get(fidx)
        if H_i2f is not None:
            H_p2i = S_up @ np.linalg.inv(H_i2f)
            pf = pl_by.get(int(fidx), empty_pl)
            pkf = pk_by.get(int(fidx))
            raw_st = sticks_by_frame.get(fidx, [])
            st_out = []
            blade_centers: list[tuple[float, float]] = []
            for s in raw_st:
                if s["kind"] == "blade":
                    bx1, by1, bx2, by2 = s["box_n"]
                    b_px = [bx1 * out_w, by1 * out_h, bx2 * out_w, by2 * out_h]
                    blade_centers.append((0.5 * (b_px[0] + b_px[2]), 0.5 * (b_px[1] + b_px[3])))
                    st_out.append({"kind": "blade", "team": s["team"], "score": s["score"], "box": b_px})
            for s in raw_st:
                if s["kind"] == "shaft" and len(s.get("poly_n", [])) >= 3:
                    poly_px = np.array([[p[0] * out_w, p[1] * out_h] for p in s["poly_n"]], dtype=np.float64)
                    # PCA rigid-rod filter: reject non-stick blobs (gloves/skates/ads with aspect < 3.5)
                    mu = poly_px.mean(axis=0)
                    centered = poly_px - mu
                    cov = np.cov(centered.T) if len(poly_px) >= 4 else np.eye(2)
                    eigvals, eigvecs = np.linalg.eigh(cov)
                    l_min, l_max = max(float(eigvals[0]), 1e-3), max(float(eigvals[1]), 1e-3)
                    if math.sqrt(l_max / l_min) < 3.2:
                        continue
                    v_dir = eigvecs[:, 1]
                    proj = centered @ v_dir
                    p_a = mu + float(proj.min()) * v_dir
                    p_b = mu + float(proj.max()) * v_dir
                    # A real shaft is a few feet. A line across the ice is a mask, not a stick.
                    if math.hypot(float(p_a[0] - p_b[0]), float(p_a[1] - p_b[1])) > 0.18 * out_w:
                        continue
                    # Orient p_top (hands) -> p_bot (ice/hosel)
                    p_top, p_bot = (p_a, p_b) if p_a[1] < p_b[1] else (p_b, p_a)
                    # Snap shaft hosel to nearest fused blade center within 2.8% frame width
                    best_d = 0.028 * out_w
                    best_b = None
                    for bcx, bcy in blade_centers:
                        d_b = math.hypot(p_bot[0] - bcx, p_bot[1] - bcy)
                        if d_b <= best_d:
                            best_d = d_b
                            best_b = (bcx, bcy)
                    if best_b is not None:
                        p_bot = np.array(best_b, dtype=np.float64)
                    st_out.append({
                        "kind": "shaft", "team": s["team"], "score": s["score"],
                        "poly": poly_px.tolist(),
                        "axis": [[float(p_top[0]), float(p_top[1])], [float(p_bot[0]), float(p_bot[1])]],
                    })
            out = RM.render_modern_frame(
                fr_out, pf, st_out, pkf, H_p2i=H_p2i, residual_ft=res_map.get(fidx),
                all_players_df=pl_4k, frame_idx=fidx,
                team_logos=team_logos, team_names=team_names, state=state,
                events_df=events_df, t_sec=fidx / fps_in, system_info=info or last_sys,
            )
        else:
            # No rink lines or player tracks when the homography is gone (celebration /
            # close-up). The play log and minimap stay — they don't need the ice plane.
            out = fr_out if fr_out is not fr else fr.copy()
            info = sys_by_frame.get(fidx) or last_sys
            card = RM._draw_events_overlay(
                (out.shape[1], out.shape[0]), events_df, fidx / fps_in,
                team_logos=team_logos, team_names=team_names, state=state,
            )
            if card is not None:
                sprite, (cx, cy) = card
                RM._blend_rgba(out, sprite, cx, cy)
            mini = RM._draw_minimap(
                (out.shape[1], out.shape[0]), empty_pl, None,
                system_info=info, state=state,
            )
            if mini is not None:
                sprite, (mx, my) = mini
                RM._blend_rgba(out, sprite, mx, my)
        assert proc.stdin is not None
        proc.stdin.write(out.tobytes())
    assert proc.stdin is not None
    proc.stdin.close()
    rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"ffmpeg exited with code {rc}")
    Path(tmp_out).replace(args.out)
    _dump_fallbacks(cache)
    print(f"SAVED_OK ({out_w}x{out_h}): {args.out}")


if __name__ == "__main__":
    main()
