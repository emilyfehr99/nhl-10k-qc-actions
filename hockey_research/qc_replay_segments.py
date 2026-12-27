#!/usr/bin/env python3
"""QC pass over long replay-API segments — the production content shape.

qc-3clips tests 45s NHL.com highlight clips (single clean camera angle).
Production runs multi-minute segments of full-game replays (camera cuts,
replays, uncalibrated angles) — this script QCs that shape instead.

Reuses the whole stack: video-pull API download -> render ->
build_events_from_cache (scorebug reconcile + optional adjudication) ->
qc_clip flags. There is no per-segment NHL play-by-play truth, so status is
flag-driven (qc_hard_fail) plus scorebug-goal accounting.

    python -m hockey_research.qc_replay_segments \
        --url "https://share.google/..." --q "<slug>" --index 0 \
        --start 300 --end 900

    # or N contiguous windows of --segment-s starting at --from
    python -m hockey_research.qc_replay_segments --url ... --index 0 \
        --from 300 --segment-s 600 --n 2
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "hockey_research"))

import qc_few_clips as QCX  # noqa: E402
import game_videos as GV  # noqa: E402
from hockey_research.overlay_goals import cache_ready, render_command, weights_dir  # noqa: E402


def _windows(args) -> list[tuple[float, float]]:
    if args.start is not None and args.end is not None:
        return [(float(args.start), float(args.end))]
    seg = float(args.segment_s)
    n = int(args.n)
    t0 = float(args.from_)
    return [(t0 + i * seg, t0 + (i + 1) * seg) for i in range(n)]


def run_segment(work: Path, src: Path, home: str, away: str, nframes: int,
                stride: int, batch: int, width: int, timeout_s: float) -> tuple[int, bool]:
    cache = work / "cache"
    out = work / "overlay.mp4"
    cmd = render_command(
        video=src, nframes=nframes, home=home, away=away,
        cache=cache, out=out, stride=stride, batch_size=batch,
        work_width=width, reuse=cache_ready(cache),
    )
    cmd.append("--skip-sticks")
    # QC parity with qc-3clips: full-res puck net on short windows.
    cmd += ["--puck-imgsz", "960", "--player-every", "1", "--puck-crop", "0"]
    env = dict(os.environ)
    env["HOCKEY_WEIGHTS_DIR"] = str(weights_dir())
    env["PYTHONUNBUFFERED"] = "1"
    log = work / "render.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    timed_out = False
    with open(log, "w") as lf:
        proc = subprocess.Popen(cmd, cwd=str(ROOT), env=env,
                                stdout=lf, stderr=subprocess.STDOUT, text=True)
        try:
            rc = proc.wait(timeout=timeout_s)
        except subprocess.TimeoutExpired:
            proc.kill()
            rc, timed_out = -1, True
    return rc, timed_out


def _calibrated_frac(work: Path) -> float | None:
    """Parse 'CALIBRATED: X/Y (Z%)' from render.log → calibrated fraction."""
    try:
        for line in (work / "render.log").read_text(errors="replace").splitlines():
            if "CALIBRATED:" in line:
                seg = line.split("CALIBRATED:", 1)[1].strip()
                num = seg.split("(", 1)[0].strip().split("/")
                if len(num) == 2:
                    cal, tot = int(num[0]), int(num[1])
                    return cal / tot if tot else 0.0
    except Exception:
        pass
    return None


def _dump_frames(src: Path, work: Path, nframes: int, n: int = 6) -> Path | None:
    """Tile ~n evenly-spaced frames — visual check for uncalibrated runs."""
    tile = work / "debug_frames.jpg"
    if tile.exists():
        return tile
    try:
        step = max(1, int(nframes) // n)
        cmd = ["ffmpeg", "-y", "-v", "quiet", "-i", str(src),
               "-vf", f"select='not(mod(n\\,{step}))',scale=640:-1,tile=3x2",
               "-frames:v", "1", str(tile)]
        r = subprocess.run(cmd, capture_output=True, timeout=180)
        return tile if r.returncode == 0 and tile.exists() else None
    except Exception:
        return None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default=os.environ.get("VIDEO_PULL_URL", GV.SHARE))
    ap.add_argument("--q", default="", help="substring filter to pin the game")
    ap.add_argument("--page", default="1")
    ap.add_argument("--index", type=int, default=0)
    ap.add_argument("--start", type=float, default=None)
    ap.add_argument("--end", type=float, default=None)
    ap.add_argument("--from", dest="from_", type=float, default=0.0)
    ap.add_argument("--segment-s", type=float, default=600.0)
    ap.add_argument("--n", type=int, default=1)
    ap.add_argument("--stride", type=int, default=int(os.environ.get("QC_STRIDE", "4")))
    ap.add_argument("--batch", type=int, default=int(os.environ.get("QC_BATCH", "2")))
    ap.add_argument("--width", type=int, default=int(os.environ.get("QC_WORK_WIDTH", "960")))
    ap.add_argument("--timeout", type=float, default=float(os.environ.get("CLIP_TIMEOUT_SEC", "3600")))
    ap.add_argument("--quality", default="720")
    ap.add_argument("--workdir", default="/tmp/qc_replay")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    GV.ensure_api()
    page_i = int(args.page)
    index_i = int(args.index)
    link_title = ""
    try:
        meta = GV.probe(args.url, index_i, page_i, args.q or None)
    except Exception as e:
        # The listing shifts as new games are added — a q-pinned game can
        # drift to a later page. Scan a few pages for a match before failing.
        print(f"[qc-replay] probe p{page_i} failed ({type(e).__name__}); scanning pages", flush=True)
        meta = None
        for p in range(1, 5):
            if p == page_i:
                continue
            try:
                body = GV.links(args.url, p, args.q or None)
                items = body.get("links") or []
                if items:
                    # probe() does not return the listing title — take it
                    # from the matched link item like build_plan does
                    link_title = str(items[min(index_i, len(items) - 1)].get("title") or "")
                    meta = GV.probe(args.url, min(index_i, len(items) - 1), p, args.q or None)
                    page_i, index_i = p, min(index_i, len(items) - 1)
                    print(f"[qc-replay] matched on page {p}", flush=True)
                    break
            except Exception:
                continue
        if meta is None:
            raise
    title = str(meta.get("title") or "") or link_title
    if not title:
        # probe() lacks title on some backends — recover it from the listing
        try:
            items = (GV.links(args.url, page_i, args.q or None).get("links") or [])
            if items:
                title = str(items[min(index_i, len(items) - 1)].get("title") or "")
        except Exception:
            pass
    video_url = str(meta.get("video_source") or "")
    home, away = GV.teams_from_title(title)
    duration = float(meta.get("duration") or 0.0)
    print(f"[qc-replay] {title} home={home} away={away} dur={duration:.0f}s "
          f"video={video_url[:80]}", flush=True)

    workdir = Path(args.workdir)
    reports = []
    for w0, w1 in _windows(args):
        if duration and w1 > duration:
            w1 = duration
        if w1 - w0 < 30:
            print(f"[qc-replay] skip {w0:.0f}-{w1:.0f}: <30s", flush=True)
            continue
        key = f"{int(w0)}-{int(w1)}"
        work = workdir / key
        work.mkdir(parents=True, exist_ok=True)
        src = work / "source.mp4"
        if not (src.exists() and src.stat().st_size > 50_000):
            print(f"[qc-replay] dl {key} ...", flush=True)
            params = GV.download_query(args.url, index_i, args.quality,
                                       w0, w1, page_i, args.q or None)
            GV._download(params, src)
        import cv2
        cap = cv2.VideoCapture(str(src))
        nframes = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        cap.release()
        if nframes < 30:
            reports.append({"window": key, "status": "no_frames", "n_events": 0})
            continue

        print(f"[qc-replay] render {key} frames={nframes} ...", flush=True)
        rc, timed_out = run_segment(work, src, home, away, nframes,
                                    args.stride, args.batch, args.width, args.timeout)
        cal = _calibrated_frac(work)
        if cal is not None and cal < 0.02:
            tile = _dump_frames(src, work, nframes)
            print(f"[qc-replay] {key} calibrated={cal:.3f} — dumped {tile}", flush=True)
        cdir = QCX.find_cache(work, work / "cache")
        if cdir is None:
            reports.append({"window": key, "status": "timeout" if timed_out else "render_fail",
                            "n_events": 0, "rc": rc, "calibrated_frac": cal})
            print(f"[qc-replay] FAIL {key} rc={rc} timeout={timed_out} no_cache", flush=True)
            continue
        if cal is not None and cal < 0.02:
            reports.append({"window": key, "status": "uncalibrated", "n_events": 0,
                            "calibrated_frac": cal})
            print(f"[qc-replay] {key} uncalibrated — skipping events", flush=True)
            continue
        try:
            ev, analytics, flags, extra = QCX.build_events_from_cache(
                cdir, work, home, away, end=nframes)
        except Exception as e:
            reports.append({"window": key, "status": "events_fail", "n_events": 0,
                            "err": str(e)[:200], "calibrated_frac": cal})
            print(f"[qc-replay] FAIL {key} events_err={e}", flush=True)
            continue

        QCX.playlog_lines(ev)  # noqa: F841  (kept for parity; playlog written below)
        (work / "playlog.json").write_text(json.dumps(QCX.playlog_lines(ev), indent=2, default=str))

        hard = [f for f in flags if f.get("severity") == "hard"]
        n_goal = int((ev["event"] == "GOAL").sum()) if len(ev) else 0
        sb = extra.get("scorebug") or {}
        status = "qc_hard_fail" if hard else "ok"
        reports.append({
            "window": key, "status": status, "n_events": int(len(ev)),
            "n_goals": n_goal, "n_hard_flags": len(hard),
            "scorebug": sb, "stoppage_events": extra.get("stoppage_events"),
            "adjudication": extra.get("adjudication"),
            "calibrated_frac": cal,
            "live_s": (analytics.get("summary") or {}).get("live_calibrated_s"),
        })
        print(f"[qc-replay] {key} {status} events={len(ev)} goals={n_goal} "
              f"sb_changes={sb.get('n_changes')} hard={[f.get('check') for f in hard]}",
              flush=True)

    out = Path(args.out) if args.out else workdir / "qc_replay_report.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    summary = {
        "title": title, "home": home, "away": away, "video_source": video_url,
        "windows": _windows(args), "reports": reports,
        "ok": sum(1 for r in reports if str(r.get("status", "")).startswith("ok")),
        "total": len(reports),
    }
    out.write_text(json.dumps(summary, indent=2, default=str))
    print(f"[qc-replay] DONE ok={summary['ok']}/{summary['total']} -> {out}", flush=True)
    return 0 if summary["ok"] == summary["total"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
