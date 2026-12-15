"""Per-frame feature extraction for stick-geometry research.

Reuses the production detectors/pose/tracking in run_vitpose_hockey.py, plus overdetermined
manifold-refined CVFH rink-plane homography (rink.py) so every player, stick blade, and puck
is mapped to NHL rink feet with physical consistency.
"""
from __future__ import annotations

from collections import Counter, defaultdict
import math
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import run_vitpose_hockey as rv  # noqa: E402
import rink  # noqa: E402

DEVICE_DEFAULT = "mps"


def load_models(device: str):
    import torch
    from rfdetr import RFDETRNano, from_checkpoint
    from transformers import AutoProcessor, VitPoseForPoseEstimation
    from ultralytics import YOLO

    if device == "mps" and not torch.backends.mps.is_available():
        device = "cpu"
    M = {"device": device}
    M["hockey_det"] = YOLO(str(ROOT / "yolo_ultralytics/HockeyAI_model_weight.pt"))
    M["rf_det"] = from_checkpoint(str(ROOT / "rfdetr/ref-and-player-v1.pt"), trust_checkpoint=True)
    M["seg2"] = YOLO(str(ROOT / "yolo_ultralytics/stick_seg_v2.pt"))
    M["det3"] = YOLO(str(ROOT / "yolo_ultralytics/stick_det_v3.pt"))
    M["cvfh_sp"] = rink.make_cvfh_processor(ROOT / "yolo_ultralytics/cvfh_segmentation.pt")
    M["crowd"] = YOLO(str(ROOT / "yolo_ultralytics/yolo11m-pose.pt"))
    pk_v2 = ROOT / "yolo_ultralytics/puck_det_v2.pt"
    pk_v1 = ROOT / "yolo_ultralytics/puck_det_v1.pt"
    M["puck"] = YOLO(str(pk_v2 if pk_v2.exists() else pk_v1))
    M["team"] = RFDETRNano(pretrain_weights=str(ROOT / "rfdetr/numbers-and-team-v4.pt"), resolution=640)
    shaft_p = ROOT / "yolo_ultralytics/stick_shaft_seg_v1.pt"
    M["shaft_seg"] = YOLO(str(shaft_p)) if shaft_p.exists() else None
    M["processor"] = AutoProcessor.from_pretrained("usyd-community/vitpose-base-simple")
    M["vitpose"] = VitPoseForPoseEstimation.from_pretrained("usyd-community/vitpose-base-simple").to(device).eval()
    return M


class ClipState:
    """Stateful pieces that persist across frames of one clip."""

    def __init__(self, fps: float):
        self.fps = fps
        self.tracker = rv.SimpleByteTrack(high_thr=0.45, low_thr=0.18, match_iou=0.25, max_lost=15)
        self.smoother = rv.TrackedPoseSmoother(fps=fps, conf_thr=0.30, max_bridge=2)
        self.foot_filters: dict[int, tuple[rv.OneEuroFilter, rv.OneEuroFilter]] = {}
        self.team_votes: dict[int, Counter] = defaultdict(Counter)
        self.role_votes: dict[int, Counter] = defaultdict(Counter)
        self.last_H_inv: np.ndarray | None = None
        self.prev_gray: np.ndarray | None = None
        self.prev_t: float | None = None


def _ice_mask_from_cvfh(frame: np.ndarray, raw_masks: dict[str, np.ndarray] | None) -> np.ndarray:
    """Reuse CVFH Rink mask directly (avoids running CVFH YOLO twice per frame), else HSV fallback."""
    if raw_masks and "Rink" in raw_masks and np.any(raw_masks["Rink"]):
        ice = (raw_masks["Rink"].astype(np.uint8)) * 255
        return cv2.dilate(ice, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (29, 29)))
    return rv.compute_ice_mask(frame, cvfh_seg=None)


def process_frame(frame: np.ndarray, frame_idx: int, t_sec: float, M: dict, S: ClipState) -> dict:
    h, w = frame.shape[:2]
    dev = M["device"]
    dt = (t_sec - S.prev_t) if (S.prev_t is not None and t_sec > S.prev_t) else (1.0 / S.fps)
    out = {"frame": frame_idx, "t": t_sec, "players": [], "sticks": [], "pucks": [], "rink": None}

    # 1) Single-pass CVFH segmentation -> ice mask + rink features/raw_masks
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    # Detect broadcast camera cuts (hard angle change) so homography/filters reset cleanly instead of holding stale H
    if S.prev_gray is not None and S.prev_gray.shape == gray.shape:
        h1 = cv2.calcHist([S.prev_gray], [0], None, [32], [0, 256])
        h2 = cv2.calcHist([gray], [0], None, [32], [0, 256])
        cv2.normalize(h1, h1); cv2.normalize(h2, h2)
        if float(cv2.compareHist(h1, h2, cv2.HISTCMP_CORREL)) < 0.65 or float(cv2.absdiff(S.prev_gray, gray).mean()) > 38.0:
            S.last_H_inv = None
            S.foot_filters.clear()
            S.prev_gray = None
    seg = M["cvfh_sp"].process_frame(frame)
    raw_masks = seg.get("raw_masks") or {}
    ice = _ice_mask_from_cvfh(frame, raw_masks)

    # 2) People -> ViTPose -> consensus gate -> sanitize -> appearance-aware ByteTrack -> smooth -> re-sanitize
    #    (Run BEFORE ORB homography fallback so moving skaters are masked out of ORB keypoints!)
    boxes, scores, cids, multi = rv.detect_people_multiscale(frame, M["hockey_det"], M["rf_det"], ice, crowd_det=M["crowd"], device=dev)
    kxy, ksc = rv.vitpose_predict_boxes(frame, boxes, M["processor"], M["vitpose"], device=dev, flip_tta=True)
    boxes, scores, cids, kxy, ksc = rv.filter_valid_poses(boxes, scores, cids, multi, kxy, ksc)
    kxy, ksc = rv.sanitize_poses(boxes, kxy, ksc, ice)
    t_boxes, t_scores, t_ids = S.tracker.update(boxes, scores, frame_bgr=frame)
    idx = []
    if len(t_boxes):
        iou, _ = rv.box_metrics(t_boxes, boxes)
        idx = [int(np.argmax(iou[k])) for k in range(len(t_boxes))]
    k_xy = kxy[idx].copy() if idx else np.zeros((0, 17, 2), np.float32)
    k_sc = ksc[idx].copy() if idx else np.zeros((0, 17), np.float32)
    cids_t = cids[idx].copy() if idx else np.zeros((0,), int)
    for j in range(len(t_boxes)):
        k_xy[j], k_sc[j] = S.smoother.update(int(t_ids[j]), k_xy[j], k_sc[j], dt=dt)
    # Post-smoother anatomical re-sanitization guarantees 0 bone-length violations after bridging/filtering
    if len(t_boxes):
        k_xy, k_sc = rv.sanitize_poses(t_boxes, k_xy, k_sc, ice)

    # 3) Overdetermined manifold-refined homography + player-masked ORB fallback + exact PGL(3) smoothing
    rres = rink.solve_homography_from_features(seg.get("features", {}), (h, w), raw_masks=raw_masks)
    H_inv = None
    h_source = "none"
    if rres is not None:
        H_cand = np.array(rres["H_image_to_feet"], dtype=np.float64)
        accept = True
        if S.last_H_inv is not None:
            grid = np.array([[w * fx, h * fy] for fx in (0.25, 0.5, 0.75) for fy in (0.35, 0.55, 0.75)])
            p_old = rink.image_to_feet(S.last_H_inv, grid)
            p_new = rink.image_to_feet(H_cand, grid)
            if float(np.median(np.linalg.norm(p_new - p_old, axis=1))) > 8.0:
                accept = False
        if accept:
            if S.last_H_inv is None:
                H_inv = H_cand
            else:
                # Predict-then-update: warp H_{t-1} forward with ORB camera pan first (eliminates EMA pan lag),
                # then fuse fresh manifold fit with alpha=0.35 (eliminates feature-count snaps).
                H_pred = (
                    rink.chain_homography_orb(S.prev_gray, gray, S.last_H_inv, exclude_boxes=t_boxes if len(t_boxes) else None)
                    if S.prev_gray is not None
                    else None
                )
                H_prior = H_pred if H_pred is not None else S.last_H_inv
                H_inv = rink.smooth_homography_pgl3(H_prior, H_cand, alpha=0.35 if H_pred is not None else 0.60, frame_hw=(h, w))
            h_source = "fresh"
            out["rink"] = {
                "source": h_source,
                "residual_px": rres["residual_px"],
                "residual_ft": rres["residual_ft"],
                "n_constraints": rres["n_constraints"],
                "groups": rres["groups"],
                "n_pts": rres["n_pts"],
            }
    if H_inv is None and S.last_H_inv is not None and S.prev_gray is not None:
        chained = rink.chain_homography_orb(S.prev_gray, gray, S.last_H_inv, exclude_boxes=t_boxes if len(t_boxes) else None)
        if chained is not None:
            H_inv = chained
            h_source = "orb"
        else:
            H_inv = S.last_H_inv
            h_source = "hold"
        out["rink"] = {
            "source": h_source,
            "residual_px": float("nan"),
            "residual_ft": float("nan"),
            "n_constraints": 0,
            "groups": [],
            "n_pts": 0,
        }
    elif H_inv is None:
        H_inv = S.last_H_inv

    if H_inv is not None and out["rink"] is not None:
        out["rink"]["H_image_to_feet"] = H_inv.tolist()

    # Homography-compensated temporal motion map on ice (suppresses static ice marks for puck prior)
    motion_map = None
    if S.prev_gray is not None and S.last_H_inv is not None and H_inv is not None:
        try:
            H_prev_to_curr = np.linalg.inv(H_inv) @ S.last_H_inv
            warped_prev = cv2.warpPerspective(S.prev_gray, H_prev_to_curr, (w, h))
            motion_map = cv2.absdiff(gray, warped_prev)
        except np.linalg.LinAlgError:
            motion_map = None
    S.last_H_inv = H_inv
    S.prev_gray = gray
    S.prev_t = t_sec

    # 4) Track-level temporal majority voting for role & team + smoothed ankle-consistent foot projection
    raw_teams = rv.classify_teams(frame, t_boxes, cids_t, M["team"], k_xy, k_sc) if len(t_boxes) else []
    voted_cids = np.zeros(len(t_boxes), dtype=int)
    player_feet_px: list[tuple[float, float]] = []
    player_feet_ft: list[tuple[float, float]] = []
    for j in range(len(t_boxes)):
        tid = int(t_ids[j])
        S.role_votes[tid][int(cids_t[j])] += float(t_scores[j])
        role_cid = int(S.role_votes[tid].most_common(1)[0][0])
        voted_cids[j] = role_cid

        if role_cid == 6:
            team = ""
        else:
            rt = raw_teams[j] if j < len(raw_teams) else ""
            if rt:
                S.team_votes[tid][rt] += 1
            team = S.team_votes[tid].most_common(1)[0][0] if S.team_votes[tid] else rt

        x1, y1, x2, y2 = t_boxes[j]
        bh = max(float(y2 - y1), 20.0)
        # Accept >=0.30 (matches TrackedPoseSmoother bridging conf) so bridged ankles never teleport to bbox bottom!
        ank = [k_xy[j, i] for i in (15, 16) if k_sc[j, i] >= 0.30]
        raw_foot = np.mean(np.stack(ank), axis=0) if ank else np.array([0.5 * (x1 + x2), y2 - 0.05 * bh], dtype=np.float32)
        if tid not in S.foot_filters:
            S.foot_filters[tid] = (rv.OneEuroFilter(S.fps, min_cutoff=1.8, beta=0.06), rv.OneEuroFilter(S.fps, min_cutoff=1.8, beta=0.06))
        ffx, ffy = S.foot_filters[tid]
        foot = np.array([ffx(float(raw_foot[0]), dt=dt), ffy(float(raw_foot[1]), dt=dt)], dtype=np.float32)
        foot_ft = rink.image_to_feet(H_inv, foot[None])[0] if H_inv is not None else (np.nan, np.nan)
        player_feet_px.append((float(foot[0]), float(foot[1])))
        player_feet_ft.append((float(foot_ft[0]), float(foot_ft[1])))

        rec = {
            "track_id": tid,
            "role_cid": role_cid,
            "team": team,
            "x1": float(x1), "y1": float(y1), "x2": float(x2), "y2": float(y2),
            "score": float(t_scores[j]),
            "foot_x_px": float(foot[0]), "foot_y_px": float(foot[1]),
            "foot_x_ft": float(foot_ft[0]), "foot_y_ft": float(foot_ft[1]),
        }
        for i in range(17):
            rec[f"kx{i}"] = float(k_xy[j, i, 0])
            rec[f"ky{i}"] = float(k_xy[j, i, 1])
            rec[f"ks{i}"] = float(k_sc[j, i])
        out["players"].append(rec)

    # 5) Sticks: center-NMS deduplicated fused detector -> gravity + rink-reach Hungarian assignment
    s_boxes, s_scores, _ = rv.detect_sticks_fused(frame, M["det3"], M["seg2"], ice, device=dev, shaft_seg=M.get("shaft_seg"))
    assigned = rv.assign_sticks_to_players(gray, s_boxes, t_boxes, k_xy, k_sc, voted_cids, return_pi=True, H_inv=H_inv) if len(s_boxes) and len(t_boxes) else {}
    for bi, sb in enumerate(s_boxes):
        chain = assigned.get(bi)
        rec = {
            "stick_idx": bi, "det_score": float(s_scores[bi]), "track_id": -1,
            "blade_x": np.nan, "blade_y": np.nan, "wrist_x": np.nan, "wrist_y": np.nan,
            "blade_ft_x": np.nan, "blade_ft_y": np.nan, "blade_on_ice": False,
            "box_x1": float(sb[0]), "box_y1": float(sb[1]), "box_x2": float(sb[2]), "box_y2": float(sb[3]),
        }
        if chain is not None:
            (w_top, w_bot, blade), pi = chain
            rec.update({
                "track_id": int(t_ids[pi]), "blade_x": blade[0], "blade_y": blade[1],
                "wrist_x": w_bot[0], "wrist_y": w_bot[1],
            })
            bh_p = max(float(t_boxes[pi, 3] - t_boxes[pi, 1]), 20.0)
            foot_y_px = player_feet_px[pi][1]
            reach_ok = True
            if H_inv is not None:
                bf = rink.image_to_feet(H_inv, np.array([[blade[0], blade[1]]]))[0]
                rec["blade_ft_x"], rec["blade_ft_y"] = float(bf[0]), float(bf[1])
                fx_ft, fy_ft = player_feet_ft[pi]
                if np.isfinite(fx_ft) and np.isfinite(bf[0]):
                    reach_ok = math.hypot(float(bf[0]) - fx_ft, float(bf[1]) - fy_ft) <= 8.5
            # Physical blade-on-ice: elevation near skate plane AND within physical stick reach
            rec["blade_on_ice"] = bool((blade[1] >= foot_y_px - 0.28 * bh_p) and reach_ok)
        out["sticks"].append(rec)

    # 6) Pucks: center-NMS deduplicated + homography-compensated temporal motion energy
    p_boxes, p_scores = rv.detect_pucks(frame, ice, puck_yolo=M["puck"], hockey_det=M["hockey_det"], device=dev)
    for pb, ps in zip(p_boxes, p_scores):
        cx, cy = 0.5 * (pb[0] + pb[2]), 0.5 * (pb[1] + pb[3])
        pf = rink.image_to_feet(H_inv, np.array([[cx, cy]]))[0] if H_inv is not None else (np.nan, np.nan)
        m_energy = float("nan")
        if motion_map is not None:
            ix, iy = int(np.clip(cx, 0, w - 1)), int(np.clip(cy, 0, h - 1))
            patch = motion_map[max(0, iy - 6) : min(h, iy + 7), max(0, ix - 6) : min(w, ix + 7)]
            m_energy = float(patch.mean()) if patch.size else 0.0
        out["pucks"].append({"px": float(cx), "py": float(cy), "score": float(ps), "x_ft": float(pf[0]), "y_ft": float(pf[1]), "motion_energy": m_energy})

    return out
