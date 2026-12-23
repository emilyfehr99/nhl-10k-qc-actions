#!/usr/bin/env python3
"""Self-train the CVFH rink segmentation model on broadcasts it under-segments.

Frames whose camera shot was solved by fixed-tripod PTZ bundle adjustment (h_method == "ba_ptz", line
residual well under 1 ft) carry an exact image->rink homography. Projecting the NHL rink diagram through it
gives pixel-exact masks for every line/circle/crease in that broadcast style, including the ones CVFH missed
(condensed NYI@PIT: faint blue lines, goal lines on the high end camera). Goal nets are 3-D, so their labels
come from the current model. A replay set of current-model predictions on highlight clips from other arenas
keeps the model from forgetting what already works.

build  : FG chunk caches (homographies.npz + meta.json) + game video (+ replay clips) -> YOLO-seg dataset
train  : fine-tune from the current weights on CPU
gate   : val mask mAP50 on target + replay splits, new vs current -> gate.json (publish only if better)
"""
from __future__ import annotations

import argparse
import json
import os
import random
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rink as RINK  # noqa: E402

NAMES = ["BlueCircle", "BlueLine", "Goal", "GoalLine", "GoalZone", "RedCenterLine", "RedCircle", "Rink"]
CID = {n: i for i, n in enumerate(NAMES)}
MIN_LINE_PX = 6  # proto masks are 1/4 resolution; thinner strips vanish from the loss
MIN_COMPONENT_PX = 40
GOOD_METHODS = ("ba_ptz",)
# Run 51233030274: full fine-tune gained +0.04 target mAP50 but lost 0.21 on other arenas (forgetting).
FREEZE_LAYERS = 10  # YOLOv8 backbone; only neck + seg head adapt to the new broadcast
REPLAY_OVERSAMPLE = 2
MAX_RES_FT = 1.0


def _rounded_rink(step_deg: float = 6.0) -> np.ndarray:
    r, hx, hy = 28.0, 100.0, RINK.RINK_HALF_WID
    pts = []
    for cx, cy, a0 in ((hx - r, hy - r, 0), (-(hx - r), hy - r, 90), (-(hx - r), -(hy - r), 180), (hx - r, -(hy - r), 270)):
        for a in np.arange(a0, a0 + 90 + 1e-6, step_deg):
            pts.append((cx + r * np.cos(np.radians(a)), cy + r * np.sin(np.radians(a))))
    return np.array(pts)


def _strip(x: float, half_w: float, y0: float, y1: float, n: int = 40) -> np.ndarray:
    ys = np.linspace(y0, y1, n)
    return np.concatenate([np.stack([np.full(n, x - half_w), ys], 1), np.stack([np.full(n, x + half_w), ys[::-1]], 1)])


def _disc(cx: float, cy: float, r: float, a0: float = 0.0, a1: float = 360.0, n: int = 72) -> np.ndarray:
    a = np.radians(np.linspace(a0, a1, n))
    pts = np.stack([cx + r * np.cos(a), cy + r * np.sin(a)], 1)
    return pts if (a1 - a0) >= 360 else np.vstack([[cx, cy], pts])


def rink_shapes() -> dict[str, list[tuple[np.ndarray, float]]]:
    """Rink-plane polygons in feet per class, with true line width (ft) for the min-pixel-width pass."""
    hw = RINK.RINK_HALF_WID
    gl = RINK.GOAL_LINE_HALF_WID
    return {
        "Rink": [(_rounded_rink(), 0.0)],
        "BlueLine": [(_strip(s * 25.0, 0.5, -hw, hw), 1.0) for s in (-1, 1)],
        "RedCenterLine": [(_strip(0.0, 0.5, -hw, hw), 1.0)],
        "GoalLine": [(_strip(s * 89.0, 1.0 / 12.0, -gl, gl), 2.0 / 12.0) for s in (-1, 1)],
        "RedCircle": [(_disc(sx * 69.0, sy * 22.0, RINK.CIRCLE_RADIUS_FT), 0.0) for sx in (-1, 1) for sy in (-1, 1)],
        "BlueCircle": [(_disc(0.0, 0.0, RINK.CIRCLE_RADIUS_FT), 0.0)],
        "GoalZone": [(_disc(89.0, 0.0, 6.0, 90, 270), 0.0), (_disc(-89.0, 0.0, 6.0, -90, 90), 0.0)],
    }


def _project(H_f2i: np.ndarray, pts_ft: np.ndarray) -> np.ndarray | None:
    p = np.hstack([pts_ft, np.ones((len(pts_ft), 1))]) @ H_f2i.T
    if np.any(p[:, 2] <= 1e-6):  # behind the camera: polygon wraps through infinity
        return None
    return p[:, :2] / p[:, 2:3]


def project_masks(H_i2f: np.ndarray, hw: tuple[int, int]) -> dict[str, np.ndarray]:
    """Per-class binary masks of the rink diagram seen through H (image->feet)."""
    h, w = hw
    H_f2i = np.linalg.inv(H_i2f)
    out = {}
    for cname, polys in rink_shapes().items():
        m = np.zeros((h, w), np.uint8)
        for pts_ft, width_ft in polys:
            uv = _project(H_f2i, pts_ft)
            if uv is None or not np.isfinite(uv).all() or np.abs(uv).max() > 1e5:
                continue
            cv2.fillPoly(m, [np.round(uv).astype(np.int32)], 1)
            if width_ft > 0:
                n = len(pts_ft) // 2
                mid = 0.5 * (uv[:n] + uv[::-1][:n])
                cv2.polylines(m, [np.round(mid).astype(np.int32)], False, 1, MIN_LINE_PX)
        if cname != "Rink":
            m &= out.get("Rink", np.ones_like(m))
        out[cname] = m
    return out


MIN_RINK_IOU = 0.85  # NJD@TBL BA frames: 0.85-0.99 when the H is right, ~0 when it is not


def rink_iou(proj: np.ndarray, pred: np.ndarray | None) -> float:
    """Independent check on the homography: projected ice vs the model's own (reliable) Rink mask."""
    if pred is None:
        return 0.0
    a, b = proj > 0, pred > 0
    return float((a & b).sum() / max((a | b).sum(), 1))


def masks_to_yolo(masks: dict[str, np.ndarray], hw: tuple[int, int]) -> list[str]:
    h, w = hw
    lines = []
    for cname, m in masks.items():
        if m is None or not np.any(m):
            continue
        cnts, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for c in cnts:
            if cv2.contourArea(c) < MIN_COMPONENT_PX or len(c) < 3:
                continue
            c = cv2.approxPolyDP(c, 1.0, True).reshape(-1, 2)
            if len(c) < 3:
                continue
            xy = np.column_stack([c[:, 0] / w, c[:, 1] / h]).clip(0, 1).ravel()
            lines.append(f"{CID[cname]} " + " ".join(f"{v:.5f}" for v in xy))
    return lines


def model_masks(model, frame: np.ndarray, classes: list[str] | None = None, conf: float = 0.25) -> dict[str, np.ndarray]:
    h, w = frame.shape[:2]
    r = model.predict(frame, conf=conf, imgsz=640, verbose=False, retina_masks=True)[0]
    out: dict[str, np.ndarray] = {}
    if r.masks is None:
        return out
    for cls, mk in zip(r.boxes.cls.cpu().numpy().astype(int), r.masks.data.cpu().numpy()):
        name = model.names[int(cls)]
        if classes is not None and name not in classes:
            continue
        mk = cv2.resize((mk > 0.5).astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST)
        out[name] = out.get(name, np.zeros((h, w), np.uint8)) | mk
    return out


def select_target_frames(chunk_dirs: list[Path], min_gap: int = 30, max_frames: int = 900) -> list[tuple[int, np.ndarray]]:
    """BA-calibrated frames (exact H) spaced >= min_gap video frames apart."""
    picks: dict[int, np.ndarray] = {}
    for d in chunk_dirs:
        meta_p, npz_p = d / "meta.json", d / "homographies.npz"
        if not (meta_p.exists() and npz_p.exists()):
            continue
        meta = json.loads(meta_p.read_text())
        hm, res = meta.get("h_method") or {}, meta.get("res_map") or {}
        npz = np.load(npz_p)
        last = -10**9
        for f in sorted(int(k) for k in hm):
            if hm[str(f)] not in GOOD_METHODS or f"H_{f}" not in npz:
                continue
            r = res.get(str(f))
            if r is None or not np.isfinite(r) or r > MAX_RES_FT or f - last < min_gap:
                continue
            picks[f] = npz[f"H_{f}"]
            last = f
    items = sorted(picks.items())
    if len(items) > max_frames:
        idx = np.linspace(0, len(items) - 1, max_frames).round().astype(int)
        items = [items[i] for i in idx]
    return items


def _write(ds: Path, split: str, stem: str, img: np.ndarray, lines: list[str]) -> None:
    (ds / "images" / split).mkdir(parents=True, exist_ok=True)
    (ds / "labels" / split).mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(ds / "images" / split / f"{stem}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 92])
    (ds / "labels" / split / f"{stem}.txt").write_text("\n".join(lines) + ("\n" if lines else ""))


def replay_clips(n_arenas: int, seed: int = 7) -> list[int]:
    """One highlight clip per home arena from early-season games (other broadcast styles)."""
    import qc_few_clips as Q

    rng = random.Random(seed)
    by_home: dict[str, list[int]] = {}
    for gid in [2025020001 + i for i in range(60)]:
        try:
            pbp = Q.get_json(f"https://api-web.nhle.com/v1/gamecenter/{gid}/play-by-play")
        except Exception:
            continue
        home = str(pbp.get("homeTeam", {}).get("abbrev", ""))
        cids = [int(p["details"]["highlightClip"]) for p in pbp.get("plays", [])
                if isinstance(p.get("details"), dict) and p["details"].get("highlightClip")]
        if home and cids:
            by_home.setdefault(home, []).extend(cids)
    homes = sorted(by_home)
    rng.shuffle(homes)
    return [rng.choice(by_home[h]) for h in homes[:n_arenas]]


def build(args) -> None:
    from ultralytics import YOLO

    ds = Path(args.out)
    if ds.exists():
        shutil.rmtree(ds)
    model = YOLO(args.weights)
    chunk_dirs = sorted(Path(p) for p in args.caches)
    items = select_target_frames(chunk_dirs, max_frames=args.max_target)
    cap = cv2.VideoCapture(args.video)
    n_val = max(1, int(round(len(items) * 0.15)))
    val_set = {f for f, _ in items[-n_val:]}  # last stretch of the game: no near-duplicate leakage
    n_t = n_rej = 0
    for f, H in items:
        cap.set(cv2.CAP_PROP_POS_FRAMES, f)
        ok, fr = cap.read()
        if not ok:
            continue
        hw = fr.shape[:2]
        masks = project_masks(np.asarray(H, float), hw)
        if masks["Rink"].mean() < 0.15:
            continue
        pred = model_masks(model, fr, classes=["Goal", "Rink"])
        if rink_iou(masks["Rink"], pred.get("Rink")) < MIN_RINK_IOU:
            n_rej += 1
            continue
        if "Goal" in pred:
            masks["Goal"] = pred["Goal"]
        _write(ds, "val_target" if f in val_set else "train", f"t{f:07d}", fr, masks_to_yolo(masks, hw))
        n_t += 1
    cap.release()
    n_r = 0
    if args.replay_arenas > 0:
        import qc_few_clips as Q

        pk = Q.policy_key()
        tmp = ds / "_clips"
        tmp.mkdir(parents=True, exist_ok=True)
        for j, cid in enumerate(replay_clips(args.replay_arenas)):
            mp4 = tmp / f"{cid}.mp4"
            try:
                if not Q.download(cid, pk, mp4):
                    continue
            except Exception as e:
                print(f"[selftrain] replay clip {cid} download failed: {e}", flush=True)
                continue
            c = cv2.VideoCapture(str(mp4))
            nf = int(c.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
            split = "val_replay" if j % 5 == 4 else "train"
            for f in np.linspace(0, max(nf - 1, 0), args.replay_frames).round().astype(int):
                c.set(cv2.CAP_PROP_POS_FRAMES, int(f))
                ok, fr = c.read()
                if not ok:
                    continue
                mk = model_masks(model, fr)
                if "Rink" not in mk:
                    continue
                lab = masks_to_yolo(mk, fr.shape[:2])
                for rep in range(REPLAY_OVERSAMPLE if split == "train" else 1):
                    _write(ds, split, f"r{cid}_{int(f):05d}_{rep}", fr, lab)
                n_r += 1
            c.release()
            mp4.unlink(missing_ok=True)
        shutil.rmtree(tmp, ignore_errors=True)
    for name, val in (("data.yaml", "images/val_target"), ("replay.yaml", "images/val_replay")):
        (ds / name).write_text(
            f"path: {ds.resolve()}\ntrain: images/train\nval: {val}\nnames:\n"
            + "".join(f"  {i}: {n}\n" for i, n in enumerate(NAMES)))
    stats = {"target_frames": n_t, "target_rejected_rink_iou": n_rej, "target_val": len(val_set), "replay_frames": n_r}
    (ds / "build.json").write_text(json.dumps(stats))
    print(f"[selftrain] built {stats}", flush=True)


def train(args) -> None:
    from ultralytics import YOLO

    m = YOLO(args.weights)
    proj = Path(args.project).resolve()  # relative projects get rehomed under ultralytics' runs_dir
    m.train(data=str((Path(args.data) / "data.yaml").resolve()), epochs=args.epochs, imgsz=640, batch=args.batch,
            device="cpu", workers=2, patience=args.patience, lr0=0.001, warmup_epochs=1, freeze=FREEZE_LAYERS, project=str(proj), name="ft",
            exist_ok=True, plots=False, verbose=False, flipud=0.0, fliplr=0.5, mosaic=0.5)
    dst = proj / "ft" / "weights" / "best.pt"
    best = Path(getattr(m.trainer, "best", "") or "")
    if best.exists() and best.resolve() != dst.resolve():
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(best, dst)
        for f in ("results.csv",):
            if (best.parent.parent / f).exists():
                shutil.copy2(best.parent.parent / f, proj / "ft" / f)
    print(f"[selftrain] best weights -> {dst} (exists={dst.exists()})", flush=True)


def _seg_map50(weights: str, yaml_p: Path) -> float | None:
    from ultralytics import YOLO

    split_dir = yaml_p.parent / [l.split(":", 1)[1].strip() for l in yaml_p.read_text().splitlines() if l.startswith("val:")][0]
    if not split_dir.exists() or not any(split_dir.iterdir()):
        return None
    r = YOLO(weights).val(data=str(yaml_p), imgsz=640, batch=8, device="cpu", plots=False, verbose=False)
    return float(r.seg.map50)


def gate(args) -> None:
    ds = Path(args.data)
    base_t, new_t = _seg_map50(args.base, ds / "data.yaml"), _seg_map50(args.new, ds / "data.yaml")
    base_r, new_r = _seg_map50(args.base, ds / "replay.yaml"), _seg_map50(args.new, ds / "replay.yaml")
    ok = bool(new_t is not None and base_t is not None and new_t >= base_t + args.min_gain
              and (base_r is None or new_r is None or new_r >= base_r - args.max_replay_drop))
    out = {"target_map50": {"base": base_t, "new": new_t}, "replay_map50": {"base": base_r, "new": new_r}, "publish": ok}
    Path(args.out).write_text(json.dumps(out, indent=2))
    print(f"[selftrain] gate {out}", flush=True)
    if os.environ.get("GITHUB_STEP_SUMMARY"):
        with open(os.environ["GITHUB_STEP_SUMMARY"], "a") as fh:
            fh.write(f"## CVFH self-train gate\n\n```\n{json.dumps(out, indent=2)}\n```\n")


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--caches", nargs="+", required=True)
    b.add_argument("--video", required=True)
    b.add_argument("--weights", required=True)
    b.add_argument("--out", required=True)
    b.add_argument("--max-target", type=int, default=900)
    b.add_argument("--replay-arenas", type=int, default=20)
    b.add_argument("--replay-frames", type=int, default=30)
    t = sub.add_parser("train")
    t.add_argument("--data", required=True)
    t.add_argument("--weights", required=True)
    t.add_argument("--project", required=True)
    t.add_argument("--epochs", type=int, default=30)
    t.add_argument("--batch", type=int, default=16)
    t.add_argument("--patience", type=int, default=8)
    g = sub.add_parser("gate")
    g.add_argument("--data", required=True)
    g.add_argument("--base", required=True)
    g.add_argument("--new", required=True)
    g.add_argument("--out", required=True)
    g.add_argument("--min-gain", type=float, default=0.02)
    g.add_argument("--max-replay-drop", type=float, default=0.05)
    a = ap.parse_args()
    {"build": build, "train": train, "gate": gate}[a.cmd](a)


if __name__ == "__main__":
    main()
