#!/usr/bin/env python3
"""Train mid-gap blade association + tune MHT margin under occ≥90% constraint.

Builds labeled blade samples from stick+H holdout gaps (truth path = last→next
linear interp). Fits logistic weights, grid-searches MHT commit margin, writes
puck_assoc_weights.json and reports PATH board.
"""
from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(ROOT / "hockey_research"))

import puck_assoc as PA
import puck_belief as PB
from eval_puck_belief_gaps import discover_caches, enrich_gaps, slice_report, _H_near


def _iter_strong_gaps(pk: pd.DataFrame, fps: float, min_gap_s: float = 0.12, min_score: float = 0.65):
    pk = pk.dropna(subset=["x_ft", "y_ft"]).copy()
    if "t" not in pk.columns:
        pk["t"] = pk["frame"].astype(float) / max(fps, 1.0)
    strong = pk[pk["score"].fillna(0) >= min_score].sort_values("frame")
    for i in range(len(strong) - 1):
        a, b = strong.iloc[i], strong.iloc[i + 1]
        gap_s = float(b["t"]) - float(a["t"])
        if gap_s < min_gap_s:
            continue
        yield a, b, gap_s


def _collect_samples(caches: list[dict], frame_wh=(1280, 720)) -> tuple[np.ndarray, np.ndarray]:
    """Label blades near truth path (pos) vs elsewhere (neg). Features use pre-gap coast vel."""
    Xs: list[np.ndarray] = []
    ys: list[float] = []
    for info in caches:
        pk, fps = info["pk"], float(info["fps"])
        for a, b, gap_s in _iter_strong_gaps(pk, fps):
            f0, f1 = int(a["frame"]), int(b["frame"])
            x0, y0 = float(a["x_ft"]), float(a["y_ft"])
            x1, y1 = float(b["x_ft"]), float(b["y_ft"])
            # Pre-gap velocity from last few strong obs (same as seed, not oracle truth dir)
            hist = pk[(pk["frame"] <= f0) & (pk["score"].fillna(0) >= 0.65)].tail(5)
            if len(hist) >= 2:
                cvx, cvy = PB._seed_velocity_multi(
                    hist["x_ft"].astype(float).tolist(),
                    hist["y_ft"].astype(float).tolist(),
                    hist["t"].astype(float).tolist(),
                )
            else:
                cvx, cvy = 0.0, 0.0
            step = max(1, (f1 - f0) // 12 or 1)
            for ff in range(f0 + step, f1, step):
                H = _H_near(info["Hmap"], ff)
                if H is None:
                    continue
                blades = PB._blade_points(info["sticks"], ff, H, frame_wh)
                if not blades:
                    continue
                alpha = (ff - f0) / max(f1 - f0, 1)
                tx = x0 + alpha * (x1 - x0)
                ty = y0 + alpha * (y1 - y0)
                dark_s = alpha * gap_s
                for bx, by, bsc, *_ in blades:
                    feats = PA.blade_features(
                        bx=float(bx), by=float(by), bsc=float(bsc), tid=-1,
                        lx=x0, ly=y0, cvx=cvx, cvy=cvy, dark_s=dark_s,
                    )
                    label = 1.0 if math.hypot(bx - tx, by - ty) <= 6.0 else 0.0
                    Xs.append(feats)
                    ys.append(label)
    if not Xs:
        return np.zeros((0, len(PA.FEATURE_NAMES))), np.zeros(0)
    return np.vstack(Xs), np.asarray(ys, dtype=float)


def _path_board(caches: list[dict], frame_wh=(1280, 720)) -> dict:
    """Match eval_puck_belief_gaps.py: score≥0.70 seed + min_obs_score=0.70."""
    all_gaps = []
    for info in caches:
        seed = info["pk"].dropna(subset=["x_ft", "y_ft"])
        seed = seed[seed["score"] >= 0.70].copy()
        if len(seed) < 4:
            continue
        gaps = PB.evaluate_gap_forecasts(
            seed, info["pl"], info["sticks"], info["Hmap"],
            frame_wh=frame_wh, fps=float(info["fps"]),
            min_obs_score=0.70, res_map=info.get("res_map"),
        )
        if gaps is None or not len(gaps):
            continue
        gaps = enrich_gaps(gaps, info, frame_wh=frame_wh)
        all_gaps.append(gaps)
    if not all_gaps:
        return {}
    df = pd.concat(all_gaps, ignore_index=True)
    return slice_report(df)


def _pct(rep: dict, key: str) -> float:
    s = rep.get("slices", {}).get(key, {})
    return float(s.get("frac_lt_10ft", 0.0))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-weights", type=Path, default=PA.WEIGHTS_PATH)
    ap.add_argument("--out-dir", type=Path, default=ROOT / "cpb_gap_audit")
    args = ap.parse_args()

    caches = discover_caches()
    print(f"caches={len(caches)} span={sum(c['span'] for c in caches)}")
    X, y = _collect_samples(caches)
    print(f"samples={len(y)} positives={int(y.sum())} ({100*y.mean():.1f}%)")
    if len(y) >= 50 and y.sum() >= 5 and (len(y) - y.sum()) >= 5:
        aw = PA.fit_logistic(X, y, l2=0.35, lr=0.12, steps=1200)
        PA.save_weights(aw, args.out_weights)
        PA.set_weights(aw)
        print(f"wrote {args.out_weights}")
        print("w=", [round(float(v), 3) for v in aw.w], "b=", round(aw.b, 3))
    else:
        print("insufficient samples — keeping default/prior weights")
        PA.set_weights(PA.load_weights(args.out_weights if args.out_weights.exists() else None))

    # Coarse grid under occ≥90% (full cartesian is too expensive on 11 clips)
    best = None
    grid = [
        # margin, commit, dark_p, min_leave
        (0.20, 2, 0.58, 12.0),
        (0.25, 2, 0.62, 14.0),
        (0.30, 3, 0.65, 14.0),
        (0.40, 3, 0.68, 16.0),
        (0.50, 3, 0.72, 16.0),
        (0.60, 4, 0.72, 18.0),
        (0.75, 4, 0.78, 20.0),
        (0.25, 3, 0.55, 12.0),
        (0.35, 2, 0.60, 12.0),
        (0.15, 2, 0.55, 12.0),
    ]
    for margin, commit, dark_p, min_leave in grid:
        PB.MHT_ASSOC_MARGIN = margin
        PB.MHT_COMMIT_FRAMES = commit
        PB.MHT_DARK_OBS_P = dark_p
        PB.MHT_MIN_LEAVE_FT = min_leave
        PB.MHT_MIN_DISAGREE_FT = max(8.0, min_leave - 4.0)
        rep = _path_board(caches)
        occ = _pct(rep, "kind/occlusion")
        overall = _pct(rep, "ALL")
        play = _pct(rep, "kind/play_change")
        amb = _pct(rep, "kind/ambiguous")
        short = _pct(rep, "gap/short_<0.5s")
        print(
            f"m={margin:.2f} c={commit} p={dark_p:.2f} leave={min_leave:.0f} "
            f"all={overall:.0%} occ={occ:.0%} short={short:.0%} "
            f"play={play:.0%} amb={amb:.0%}"
        )
        if occ + 1e-9 < 0.90:
            continue
        score = overall + 0.20 * play + 0.12 * amb
        cfg = (margin, commit, dark_p, min_leave)
        if best is None or score > best[0]:
            best = (score, cfg, rep, overall, occ, play, amb, short)

    if best is None:
        PB.MHT_ASSOC_MARGIN = 0.85
        PB.MHT_COMMIT_FRAMES = 4
        PB.MHT_DARK_OBS_P = 0.80
        PB.MHT_MIN_LEAVE_FT = 20.0
        rep = _path_board(caches)
        print("No config held occ≥90%; using conservative defaults")
    else:
        _, cfg, rep, overall, occ, play, amb, short = best
        margin, commit, dark_p, min_leave = cfg
        PB.MHT_ASSOC_MARGIN = margin
        PB.MHT_COMMIT_FRAMES = commit
        PB.MHT_DARK_OBS_P = dark_p
        PB.MHT_MIN_LEAVE_FT = min_leave
        PB.MHT_MIN_DISAGREE_FT = max(8.0, min_leave - 4.0)
        raw = {
            "feature_names": list(PA.get_weights().feature_names),
            "w": [float(x) for x in PA.get_weights().w],
            "b": float(PA.get_weights().b),
            "mht_assoc_margin": margin,
            "mht_commit_frames": commit,
            "mht_dark_obs_p": dark_p,
            "mht_min_leave_ft": min_leave,
        }
        args.out_weights.write_text(__import__("json").dumps(raw, indent=2))
        print(
            f"SELECTED m={margin} c={commit} p={dark_p} leave={min_leave} "
            f"overall={overall:.0%} occ={occ:.0%} short={short:.0%} "
            f"play={play:.0%} amb={amb:.0%}"
        )

    args.out_dir.mkdir(parents=True, exist_ok=True)
    # Final board refresh via eval script path
    import json
    (args.out_dir / "mht_train_report.json").write_text(json.dumps(rep, indent=2))
    print("PATH slices:", {k: v.get("frac_lt_10ft") for k, v in rep.get("slices", {}).items()
                           if k in ("ALL", "kind/occlusion", "kind/play_change",
                                    "kind/ambiguous", "gap/short_<0.5s")})


if __name__ == "__main__":
    main()
