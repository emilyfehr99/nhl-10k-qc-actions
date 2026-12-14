"""Run the research feature extractor over a video clip and write tidy CSVs.

Outputs in <out_dir>/<clip>/:
  players.csv   one row per player per unique frame (track, role, team, rink feet, pose keypoints)
  sticks.csv    one row per detected stick per unique frame (blade/wrist px + rink ft, track link)
  pucks.csv     one row per detected puck per unique frame (px + rink ft + motion energy)
  rink.csv      per-frame homography provenance & overdetermined residual (px + ft)
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pipeline as P  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("video")
    ap.add_argument("--out-dir", default=str(Path(__file__).resolve().parent.parent / "research_features"))
    ap.add_argument("--start", type=int, default=0, help="start frame index")
    ap.add_argument("--num-frames", type=int, default=60)
    ap.add_argument("--stride", type=int, default=1)
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--device", default=P.DEVICE_DEFAULT)
    ap.add_argument("--no-dedup", action="store_true", help="keep telecined duplicate frames instead of skipping them")
    args = ap.parse_args()

    cap = cv2.VideoCapture(args.video)
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    fps = src_fps / max(args.stride, 1)
    clip = Path(args.video).stem
    out = Path(args.out_dir) / clip
    out.mkdir(parents=True, exist_ok=True)

    M = P.load_models(args.device)
    S = P.ClipState(fps=fps)

    rows = {"players": [], "sticks": [], "pucks": [], "rink": []}
    t0 = time.time()
    prev_gray = None
    skipped_dupes = 0
    for i in range(args.num_frames):
        fidx = args.start + i * args.stride
        cap.set(cv2.CAP_PROP_POS_FRAMES, fidx)
        ok, raw = cap.read()
        if not ok:
            break
        h0, w0 = raw.shape[:2]
        frame = cv2.resize(raw, (args.width, int(h0 * args.width / w0)), interpolation=cv2.INTER_AREA)
        if not args.no_dedup:
            g = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            if prev_gray is not None and float(cv2.absdiff(g, prev_gray).mean()) < 1.0:
                skipped_dupes += 1
                continue
            prev_gray = g
        rec = P.process_frame(frame, fidx, fidx / src_fps, M, S)
        for p in rec["players"]:
            rows["players"].append({"frame": fidx, "t": rec["t"], **p})
        for s in rec["sticks"]:
            rows["sticks"].append({"frame": fidx, "t": rec["t"], **s})
        for pk in rec["pucks"]:
            rows["pucks"].append({"frame": fidx, "t": rec["t"], **pk})
        if rec["rink"] is not None:
            H_flat = np.asarray(rec["rink"].get("H_image_to_feet", np.full((3, 3), np.nan)), dtype=np.float64).ravel()
            rk_row = {
                "frame": fidx,
                "t": rec["t"],
                "source": rec["rink"]["source"],
                "residual_px": rec["rink"]["residual_px"],
                "residual_ft": rec["rink"]["residual_ft"],
                "n_constraints": rec["rink"]["n_constraints"],
                "groups": ",".join(rec["rink"]["groups"]),
                "n_pts": rec["rink"]["n_pts"],
            }
            for k in range(9):
                rk_row[f"h{k}"] = float(H_flat[k])
            rows["rink"].append(rk_row)
        rk = rec["rink"] or {}
        print(
            f"frame {fidx}: players={len(rec['players'])} sticks={len(rec['sticks'])} pucks={len(rec['pucks'])} "
            f"H={rk.get('source', 'none')}(ft={rk.get('residual_ft', float('nan')):.2f},n={rk.get('n_constraints', 0)}) [{time.time() - t0:.0f}s]",
            flush=True,
        )
    cap.release()

    for name, data in rows.items():
        pd.DataFrame(data).to_csv(out / f"{name}.csv", index=False)

    # Auto-run audited tactical systems & micro-event detectors on extracted CSVs
    try:
        import systems as S, events as E
        pl_df = pd.DataFrame(rows["players"])
        pk_df = pd.DataFrame(rows["pucks"])
        if len(pl_df):
            sys_rows = []
            for f, g in pl_df.groupby("frame"):
                p_xy = None
                if len(pk_df) and (pk_df["frame"] == f).any():
                    p0 = pk_df[pk_df["frame"] == f].sort_values("score", ascending=False).iloc[0]
                    if np.isfinite(p0.get("x_ft", np.nan)) and np.isfinite(p0.get("y_ft", np.nan)):
                        p_xy = (float(p0["x_ft"]), float(p0["y_ft"]))
                sys_rows.append({"frame": int(f), **S.classify_frame_system(g, p_xy)})
            pd.DataFrame(sys_rows).to_csv(out / "systems.csv", index=False)
            E.detect_events(pl_df, pk_df).to_csv(out / "events.csv", index=False)
    except Exception as e:
        print(f"[warn] systems/events post-pass skipped: {e}")

    print(f"wrote {out} (skipped {skipped_dupes} duplicate frames, {time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
