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
import re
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


def _frame_stats(src: Path, nframes: int, n: int = 16) -> tuple[float, float, float] | None:
    """(mean luminance, mean white fraction, game-frame fraction) over ~n samples.

    Broadcast hockey ice reads bright (mean ~130-160, white 10-60%); dark
    segments — pregame shows, cinematic bumps, studio footage — sit near
    mean 30-70 with ~1% white and can never calibrate, so we skip the
    expensive render entirely.

    Averages lie on mixed windows: a 600s segment that is 80% dark pregame
    show + 20% bright promo still averages bright enough to pass, then burns
    ~40min rendering footage that calibrates ~2%. So we also return the
    fraction of sampled frames that individually look like broadcast hockey
    (lum >= 90 AND white >= 0.10) — the gate skips when that fraction is low.
    """
    import cv2
    cap = cv2.VideoCapture(str(src))
    if not cap.isOpened():
        return None
    step = max(1, int(nframes) // n)
    lum, white, game = [], [], []
    idx = 0
    while len(lum) < n:
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ok, fr = cap.read()
        if not ok:
            break
        g = cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY)
        hsv = cv2.cvtColor(fr, cv2.COLOR_BGR2HSV)
        l = float(g.mean())
        w = float(((hsv[:, :, 1] < 60) & (hsv[:, :, 2] > 180)).mean())
        lum.append(l)
        white.append(w)
        game.append(1.0 if (l >= 90.0 and w >= 0.10) else 0.0)
        idx += step
    cap.release()
    if not lum:
        return None
    return (sum(lum) / len(lum), sum(white) / len(white),
            sum(game) / len(game))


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


_DIRECT_VIDEO_RE = re.compile(
    r"(dailymotion\.com|ok\.ru|rutube\.ru|vk\.com/video|streamable\.com|"
    r"dood|filemoon|voe\.|mixdrop|streamtape|player\.html\?video=|\.(mp4|m3u8)(\?|$))",
    re.I,
)


def _is_direct_video_url(url: str) -> bool:
    return bool(_DIRECT_VIDEO_RE.search(url or ""))


def _write_report(out: Path, payload: dict) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2, default=str))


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
    ap.add_argument("--live-only", action="store_true",
                    help="ask the API to cut only broadcast-hockey live spans "
                         "(drops intermissions/pregame/non-game dead time)")
    ap.add_argument("--source-file", default="",
                    help="local pre-staged MP4 file (skips video_pull API and ok.ru completely)")
    ap.add_argument("--home", default="", help="home team abbrev (used with --source-file)")
    ap.add_argument("--away", default="", help="away team abbrev (used with --source-file)")
    ap.add_argument("--title", default="", help="optional display title (used with --source-file)")
    ap.add_argument("--window-label", default="",
                    help="optional window label like 0-300 (used with --source-file)")
    ap.add_argument("--workdir", default="/tmp/qc_replay")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    out = Path(args.out) if args.out else Path(args.workdir) / "qc_replay_report.json"
    if args.source_file:
        src_path = Path(args.source_file)
        if not src_path.is_file():
            _write_report(out, {
                "status": "missing_source_file", "error": f"not found: {src_path}",
                "ok": 0, "skipped_non_game": 0, "total": 0, "reports": [],
            })
            print(f"[qc-replay] FAIL --source-file not found: {src_path}", flush=True)
            return 1
        title = args.title or src_path.stem
        video_url = str(src_path)
        home = (args.home or "HOME").upper()
        away = (args.away or "AWAY").upper()
        import cv2
        _cap = cv2.VideoCapture(str(src_path))
        _fps = float(_cap.get(cv2.CAP_PROP_FPS) or 60.0)
        _nf = int(_cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        _cap.release()
        duration = (_nf / _fps) if _fps > 0 else 0.0
        # Derive window start/end from label (e.g. "300-600") or filename stem if present.
        w_start, w_end = 0.0, duration
        m_win = re.search(r"(\d+)[_-](\d+)", args.window_label or src_path.stem)
        if m_win:
            w_start, w_end = float(m_win.group(1)), float(m_win.group(2))
        windows = [(w_start, w_end)]
        local_src: Path | None = src_path
        print(f"[qc-replay] local source={src_path} home={home} away={away} "
              f"dur={duration:.0f}s window={w_start:.0f}-{w_end:.0f}", flush=True)
    else:
        local_src = None
        GV.ensure_api()
        page_i = int(args.page)
        index_i = int(args.index)
        link_title = ""
        try:
            meta = GV.probe(args.url, index_i, page_i, args.q or None,
                            retries=2, timeout=60.0)
        except Exception as e:
            if _is_direct_video_url(args.url):
                _write_report(out, {
                    "url": args.url, "status": "probe_fail",
                    "error": f"{type(e).__name__}: {e}",
                    "ok": 0, "skipped_non_game": 0, "total": 0, "reports": [],
                })
                print(f"[qc-replay] FAIL direct video probe failed: {type(e).__name__}: {e}",
                      flush=True)
                return 1
            # The listing shifts as new games are added — a q-pinned game can
            # drift to a later page. Scan a few pages for a match before failing.
            # Use retries=1 per page so a bad upstream doesn't multiply into an hour hang.
            print(f"[qc-replay] probe p{page_i} failed ({type(e).__name__}); scanning pages", flush=True)
            meta = None
            for attempt in range(2):
                for p in range(1, 7):
                    if p == page_i and attempt == 0:
                        continue
                    try:
                        body = GV.links(args.url, p, args.q or None,
                                        retries=1, timeout=45.0)
                        items = body.get("links") or []
                        if not items:
                            print(f"[qc-replay] page {p}: no q matches", flush=True)
                            continue
                        # q filters server-side, but pick the item with a real
                        # 'Away @ Home' title in case the listing has dupes
                        pick = next((i for i, it in enumerate(items)
                                     if " @ " in str(it.get("title") or "")), 0)
                        link_title = str(items[pick].get("title") or "")
                        meta = GV.probe(args.url, pick, p, args.q or None,
                                        retries=1, timeout=45.0)
                        page_i, index_i = p, pick
                        print(f"[qc-replay] matched on page {p}", flush=True)
                        break
                    except Exception as ex:
                        print(f"[qc-replay] page {p} attempt {attempt}: {type(ex).__name__}", flush=True)
                        continue
                if meta is not None:
                    break
                if attempt == 0:
                    time.sleep(5)
            if meta is None:
                _write_report(out, {
                    "url": args.url, "q": args.q, "status": "probe_fail",
                    "error": f"{type(e).__name__}: {e}",
                    "ok": 0, "skipped_non_game": 0, "total": 0, "reports": [],
                })
                raise
        title = str(meta.get("title") or "") or link_title
        if " @ " not in title.split(" - ", 1)[0]:
            # probe() lacks title on some backends and listing titles can be
            # degenerate (".") — re-read the listing on the resolved page, then
            # fall back to parsing team names out of the q slug itself.
            try:
                items = (GV.links(args.url, page_i, args.q or None).get("links") or [])
                if items:
                    pick = next((i for i, it in enumerate(items)
                                 if " @ " in str(it.get("title") or "")), -1)
                    if pick >= 0:
                        title = str(items[pick].get("title") or "")
            except Exception:
                pass
        video_url = str(meta.get("video_source") or "")
        duration = float(meta.get("duration") or 0.0)
        home, away = GV.teams_from_title(title)
        if (home, away) == ("HOME", "AWAY") and args.q:
            slug_teams = GV.teams_from_slug(args.q)
            if slug_teams:
                home, away = slug_teams
                print(f"[qc-replay] teams from q slug: {away}@{home}", flush=True)
        print(f"[qc-replay] {title} home={home} away={away} dur={duration:.0f}s "
              f"video={video_url[:80]}", flush=True)
        windows = _windows(args)

    workdir = Path(args.workdir)
    reports = []
    for w0, w1 in windows:
        if duration and w1 > duration and local_src is None:
            w1 = duration
        if w1 - w0 < 30 and local_src is None:
            print(f"[qc-replay] skip {w0:.0f}-{w1:.0f}: <30s", flush=True)
            continue
        key = args.window_label or f"{int(w0)}-{int(w1)}"
        work = workdir / key
        work.mkdir(parents=True, exist_ok=True)
        src = local_src if local_src is not None else work / "source.mp4"
        if local_src is None and not (src.exists() and src.stat().st_size > 50_000):
            print(f"[qc-replay] dl {key} ...", flush=True)
            params = GV.download_query(args.url, index_i, args.quality,
                                       w0, w1, page_i, args.q or None,
                                       live_only=args.live_only)
            GV._download(params, src)
        import cv2
        cap = cv2.VideoCapture(str(src))
        nframes = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        cap.release()
        if nframes < 30:
            reports.append({"window": key, "status": "no_frames", "n_events": 0})
            continue

        stats = _frame_stats(src, nframes)
        if stats is not None:
            mean_lum, white_frac, game_frac = stats
            # Skip when the window is mostly non-hockey: either uniformly dark
            # (old check) or <30% of sampled frames look like broadcast ice.
            # The fraction check catches mixed windows (bright promos/studio
            # segments lifting the average) that render ~2% calibrated.
            if (mean_lum < 90 and white_frac < 0.10) or game_frac < 0.30:
                _dump_frames(src, work, nframes)
                reports.append({"window": key, "status": "non_game_footage",
                                "n_events": 0, "mean_luminance": round(mean_lum, 1),
                                "white_frac": round(white_frac, 3),
                                "game_frac": round(game_frac, 3)})
                print(f"[qc-replay] {key} non-game footage "
                      f"(lum={mean_lum:.0f} white={white_frac:.2f} "
                      f"game={game_frac:.2f}) — skipping render",
                      flush=True)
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
    # non_game_footage is a successful determination (gate verified there's
    # nothing to QC), not a pipeline failure — count it as clean so sweeps
    # over full games don't go red on pregame/intermission windows.
    clean = sum(1 for r in reports
                if str(r.get("status", "")).startswith("ok")
                or r.get("status") == "non_game_footage")
    summary = {
        "title": title, "home": home, "away": away, "video_source": video_url,
        "windows": windows, "reports": reports,
        "ok": sum(1 for r in reports if str(r.get("status", "")).startswith("ok")),
        "skipped_non_game": sum(1 for r in reports
                                if r.get("status") == "non_game_footage"),
        "total": len(reports),
    }
    out.write_text(json.dumps(summary, indent=2, default=str))
    print(f"[qc-replay] DONE ok={summary['ok']}/{summary['total']} "
          f"skipped_non_game={summary['skipped_non_game']} -> {out}", flush=True)
    return 0 if clean == len(reports) else 1


if __name__ == "__main__":
    raise SystemExit(main())
