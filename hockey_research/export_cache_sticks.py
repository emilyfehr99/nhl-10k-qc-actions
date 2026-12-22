#!/usr/bin/env python3
"""Export sticks.json for a cache that has video + homographies.

Full-game caches without H cannot feed CPB mid-gap gates — this tool refuses
them rather than writing ice-less sticks. Usage:

  python hockey_research/export_cache_sticks.py --cache /path/to/cache
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
WEIGHTS = Path("/Users/emilyfehr8/CascadeProjects/weights/hockey/yolo_ultralytics")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", type=Path, required=True)
    ap.add_argument("--video", type=Path, default=None)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--max-frames", type=int, default=0, help="0 = all")
    args = ap.parse_args()
    cache: Path = args.cache
    H_p = cache / "homographies.npz"
    pl_p = cache / "players_tracked.csv"
    if not pl_p.exists():
        pl_p = cache / "players.csv"
    if not H_p.exists():
        print(f"REFUSE: {cache} has no homographies.npz — CPB needs H for stick ice coords")
        sys.exit(2)
    if not pl_p.exists():
        print(f"REFUSE: missing players csv in {cache}")
        sys.exit(2)

    video = args.video
    if video is None:
        for name in ("source.mp4", "clip.mp4", "video.mp4", "input.mp4"):
            if (cache / name).exists():
                video = cache / name
                break
        if video is None:
            # sibling overlays / parent
            for cand in cache.glob("*.mp4"):
                video = cand
                break
    if video is None or not video.exists():
        print(f"REFUSE: no video found for {cache}")
        sys.exit(2)

    import cv2
    import torch
    from ultralytics import YOLO

    sys.path.insert(0, str(ROOT / "hockey_research"))
    import rink as RINK

    pl_df = pd.read_csv(pl_p)
    Hraw = np.load(H_p, allow_pickle=True)
    H_i2f_map: dict[int, np.ndarray] = {}
    for k in Hraw.files:
        if not k.startswith("H_"):
            continue
        arr = np.asarray(Hraw[k], dtype=np.float64)
        if arr.shape == (3, 3) and np.isfinite(arr).all():
            H_i2f_map[int(k.split("_", 1)[1])] = arr
    if not H_i2f_map:
        print("REFUSE: empty H map")
        sys.exit(2)

    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        print(f"REFUSE: cannot open {video}")
        sys.exit(2)
    fw = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    fh = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)

    shaft_w = WEIGHTS / "stick_shaft_seg_v1.pt"
    blade_w = WEIGHTS / "stick_det_v3.pt"
    if not shaft_w.exists() or not blade_w.exists():
        print(f"REFUSE: missing stick weights under {WEIGHTS}")
        sys.exit(2)

    dev = "cuda:0" if torch.cuda.is_available() else (
        "mps" if torch.backends.mps.is_available() else "cpu"
    )
    m_shaft = YOLO(str(shaft_w))
    m_blade = YOLO(str(blade_w))

    # Collect frames that have H
    want = sorted(H_i2f_map.keys())
    if args.max_frames > 0:
        want = want[: int(args.max_frames)]

    sticks_by_frame: dict[int, list[dict]] = {}
    c_w = 1280.0 if (len(pl_df) and float(pl_df["x2"].max()) <= 1285.0 and fw > 1285) else float(fw)
    c_h = round(fh * (c_w / fw)) if c_w != float(fw) else float(fh)
    sx_p, sy_p = fw / c_w, fh / c_h

    bs = max(1, min(int(args.batch_size), 8 if dev.startswith("cuda") else 4))
    # Index video by seeking — batch decode requested frames
    for b0 in range(0, len(want), bs):
        batch_f = want[b0 : b0 + bs]
        frames_bgr = []
        ok_f = []
        for fidx in batch_f:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(fidx))
            ok, fr = cap.read()
            if not ok or fr is None:
                continue
            frames_bgr.append(fr)
            ok_f.append(int(fidx))
        if not frames_bgr:
            continue
        b_rs = m_shaft.predict(frames_bgr, imgsz=1280, conf=0.20, device=dev, verbose=False)
        b_rb = m_blade.predict(frames_bgr, imgsz=1280, conf=0.20, device=dev, verbose=False)
        for fidx, rs, rb in zip(ok_f, b_rs, b_rb):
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
        if b0 % (bs * 20) == 0:
            print(f"… {b0}/{len(want)} frames, sticks_frames={len(sticks_by_frame)}", flush=True)

    cap.release()
    out = cache / "sticks.json"
    out.write_text(json.dumps({str(k): v for k, v in sticks_by_frame.items()}))
    print(
        f"STICKS EXPORTED: {sum(len(v) for v in sticks_by_frame.values())} dets "
        f"across {len(sticks_by_frame)} frames → {out} (video={video.name} fps={fps:.1f})"
    )


if __name__ == "__main__":
    main()
