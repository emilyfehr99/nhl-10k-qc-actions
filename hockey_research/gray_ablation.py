#!/usr/bin/env python3
"""Detector input ablation: color vs grayscale vs gray+CLAHE on real highlight clips.

Only detector input changes; team/Lab classification stays on color frames. Reports, per variant:
puck frame hit-rate, mean puck conf, players/frame, and agreement with the color run
(detections within AGREE_PX / IoU>=0.5), so gains are not just extra false positives.
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(os.environ.get("HOCKEY_ROOT", "."))
sys.path.insert(0, str(ROOT / "hockey_research"))
import qc_few_clips as Q  # noqa: E402
from ultralytics import YOLO  # noqa: E402

OUT = Path(os.environ.get("HOCKEY_QC_DIR", ROOT / "gray_ablation"))
OUT.mkdir(parents=True, exist_ok=True)
W = Path(os.environ.get("HOCKEY_WEIGHTS_DIR", ROOT)) / "yolo_ultralytics"
N_FR = int(os.environ.get("GRAY_FRAMES", "90"))
STEP = int(os.environ.get("GRAY_STEP", "8"))
AGREE_PX = 12.0
SHARD, TOTAL = int(os.environ.get("QC_SHARD_INDEX", "0")), max(1, int(os.environ.get("QC_SHARD_TOTAL", "1")))


def gray3(f):
    return cv2.cvtColor(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)


_cl = cv2.createCLAHE(2.0, (8, 8))


def clahe3(f):
    return cv2.cvtColor(_cl.apply(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)), cv2.COLOR_GRAY2BGR)


VARIANTS = {"color": lambda f: f, "gray": gray3, "gray_clahe": clahe3}


def iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    i = max(0, x2 - x1) * max(0, y2 - y1)
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i
    return i / u if u > 0 else 0.0


def frames(path: Path):
    cap = cv2.VideoCapture(str(path))
    out, f = [], 0
    while len(out) < N_FR:
        ok, fr = cap.read()
        if not ok:
            break
        if f >= 120 and f % STEP == 0:
            out.append(fr)
        f += 1
    return out


def main():
    pk_m, pl_m = YOLO(str(W / "puck_det_v1.pt")), YOLO(str(W / "HockeyAI_model_weight.pt"))
    pol = Q.policy_key()
    clips = Q.pick_clips(int(os.environ.get("QC_N_CLIPS", "6")))[SHARD::TOTAL]
    rows = []
    for c in clips:
        mp4 = OUT / f"{c['clip_id']}.mp4"
        if not Q.download(c["clip_id"], pol, mp4):
            continue
        fr = frames(mp4)
        det = {}
        for name, fn in VARIANTS.items():
            X = [fn(f) for f in fr]
            t0 = time.time()
            rp = pk_m.predict(X, conf=0.12, imgsz=960, verbose=False, classes=[0])
            tp = time.time() - t0
            rl = pl_m.predict(X, conf=0.10, imgsz=640, verbose=False)
            det[name] = {
                "puck": [(r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy()) for r in rp],
                "pl": [r.boxes.xyxy.cpu().numpy()[np.isin(r.boxes.cls.cpu().numpy(), [3, 4])] for r in rl],
                "puck_s": tp,
            }
        base = det["color"]
        for name, d in det.items():
            hit = sum(1 for b, _ in d["puck"] if len(b))
            conf = [float(s.max()) for b, s in d["puck"] if len(b)]
            agree = uniq = 0
            for (bb, _), (cb, _) in zip(d["puck"], base["puck"]):
                if not len(bb):
                    continue
                if len(cb):
                    cc = np.c_[(cb[:, 0] + cb[:, 2]) / 2, (cb[:, 1] + cb[:, 3]) / 2]
                    bc = np.c_[(bb[:, 0] + bb[:, 2]) / 2, (bb[:, 1] + bb[:, 3]) / 2]
                    if np.min(np.hypot(cc[:, None, 0] - bc[None, :, 0], cc[:, None, 1] - bc[None, :, 1])) <= AGREE_PX:
                        agree += 1
                        continue
                uniq += 1
            n_pl = sum(len(b) for b in d["pl"])
            matched = sum(1 for bs, cs in zip(d["pl"], base["pl"]) for c_ in cs if any(iou(c_, b) >= 0.5 for b in bs))
            n_base = sum(len(b) for b in base["pl"])
            rows.append({
                "clip_id": c["clip_id"], "game": f"{c['away']}@{c['home']}", "variant": name, "frames": len(fr),
                "puck_hit": hit, "puck_conf": round(float(np.mean(conf)) if conf else 0.0, 3),
                "puck_agree_color": agree, "puck_unique": uniq, "players": n_pl,
                "player_recall_vs_color": round(matched / max(n_base, 1), 3), "puck_s": round(d["puck_s"], 1),
            })
            print(rows[-1], flush=True)
    (OUT / f"gray_ablation_{SHARD}.json").write_text(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
