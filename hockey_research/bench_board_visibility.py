#!/usr/bin/env python3
"""Held-out board-visibility benchmark.

Runs on real clip caches (pucks.csv, players, homographies, meta). It does not treat synthetic
tracks as accuracy. Metrics that need human labels (visibility class of a real puck) are reported
only when a label file is present; otherwise the script reports the measurable proxies:
localization of directly observed samples, reacquisition delay after an occlusion state,
calibration residual stability, and how often a detection pixel is classified as dasher.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import puck_board as PB  # noqa: E402
import rink_visibility as RV  # noqa: E402


def _load_H(cache: Path) -> dict:
    npz = np.load(cache / "homographies.npz")
    return {int(k[2:]): npz[k] for k in npz.files if k.startswith("H_")}


def score_cache(cache: Path, frame_hw=(720, 1280)) -> dict:
    pk = pd.read_csv(cache / "pucks.csv")
    H = _load_H(cache)
    meta = json.loads((cache / "meta.json").read_text()) if (cache / "meta.json").exists() else {}
    pl = pd.read_csv(cache / "players_tracked.csv") if (cache / "players_tracked.csv").exists() else None
    base_obs = pk
    if "observed" in pk.columns:
        base_obs = pk[pk["observed"].astype(str).str.lower().isin(["true", "1"])]
    meta_hw = meta.get("frame_hw") or frame_hw
    new_pk, hyps = PB.annotate_board_track(pk, H, tuple(meta_hw), players=pl)
    # Calibration stability: frame-to-frame centre motion and residual.
    recs = meta.get("calib_frames") or {}
    motions = [r["camera_motion_ft"] for r in recs.values() if r.get("camera_motion_ft") is not None]
    residuals = [r["residual_ft"] for r in recs.values() if r.get("residual_ft") is not None]
    # Dasher-pixel rate among detections that have pixels and a pose.
    dasher = ice = unknown = 0
    if "px" in pk.columns:
        for r in pk.itertuples():
            Hf = H.get(int(r.frame))
            pose = RV.pose_for_frame(Hf, frame_hw) if Hf is not None else None
            if pose is None or not np.isfinite(getattr(r, "px", np.nan)):
                unknown += 1
                continue
            surf = RV.first_surface(pose, (float(r.px), float(r.py)))["surface"]
            if surf == "dasher":
                dasher += 1
            elif surf == "ice":
                ice += 1
            else:
                unknown += 1
    # Reacquisition: frames from first occluded state to next REACQUIRED.
    reacq = []
    if "vis_state" in new_pk.columns:
        st = new_pk.sort_values("frame")
        open_f = None
        for r in st.itertuples():
            if r.vis_state in (PB.NEAR, PB.FAR) and open_f is None:
                open_f = int(r.frame)
            elif r.vis_state == PB.REACQ and open_f is not None:
                reacq.append(int(r.frame) - open_f)
                open_f = None
    obs_new = new_pk[new_pk["observed"].astype(str).str.lower().isin(["true", "1"])] if "observed" in new_pk.columns else new_pk
    return {
        "cache": str(cache),
        "rows": int(len(pk)),
        "observed_base": int(len(base_obs)),
        "observed_new": int(len(obs_new)),
        "occluded_frames": int(new_pk["vis_state"].isin([PB.NEAR, PB.FAR]).sum()) if "vis_state" in new_pk.columns else 0,
        "reacq_delays_frames": reacq,
        "reacq_median_frames": None if not reacq else float(np.median(reacq)),
        "dasher_pixel_dets": dasher,
        "ice_pixel_dets": ice,
        "unposed_dets": unknown,
        "calib_motion_med_ft": None if not motions else float(np.median(motions)),
        "calib_residual_med_ft": None if not residuals else float(np.median(residuals)),
        "hyp_frames": len(hyps),
        "note": "Visibility-class accuracy needs labelled puck visibility; not inferred from the model itself.",
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("caches", nargs="+")
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    rows = [score_cache(Path(c)) for c in a.caches]
    text = json.dumps(rows, indent=2)
    print(text)
    if a.out:
        Path(a.out).write_text(text)


if __name__ == "__main__":
    main()
