#!/usr/bin/env python3
"""Run the broadcast model on full-game video from the video-pull API.

The API is `video_pull/app.py`. This module starts it on localhost when it
is not already up, then uses the same query contract as:

    curl -OJ "http://localhost:8000/download?url=SHARE&index=20&quality=480&start=300&end=360"
    curl -OJ "http://localhost:8000/download?url=SHARE&index=20&quality=480"

    python -m hockey_research.game_videos --list
    python -m hockey_research.game_videos --only p1i6
    python -m hockey_research.game_videos --only p1i20 --start 300 --end 360
"""
from __future__ import annotations

import json
import math
import os
import re
import shutil
import subprocess
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path

from hockey_research.overlay_goals import cache_ready, render_command, weights_dir

ROOT = Path(__file__).resolve().parents[1]
SHARE = "https://share.google/y9MTiEiw6P0YHWzkG"
MAX_JOBS = 256
TARGET_SEGMENT = 600

# Longest names first so "new york rangers" wins over a shorter prefix scan.
_TEAMS = {
    "anaheim ducks": "ANA",
    "arizona coyotes": "ARI",
    "boston bruins": "BOS",
    "buffalo sabres": "BUF",
    "calgary flames": "CGY",
    "carolina hurricanes": "CAR",
    "chicago blackhawks": "CHI",
    "colorado avalanche": "COL",
    "columbus blue jackets": "CBJ",
    "dallas stars": "DAL",
    "detroit red wings": "DET",
    "edmonton oilers": "EDM",
    "florida panthers": "FLA",
    "los angeles kings": "LAK",
    "minnesota wild": "MIN",
    "montreal canadiens": "MTL",
    "nashville predators": "NSH",
    "new jersey devils": "NJD",
    "new york islanders": "NYI",
    "new york rangers": "NYR",
    "ottawa senators": "OTT",
    "philadelphia flyers": "PHI",
    "pittsburgh penguins": "PIT",
    "san jose sharks": "SJS",
    "seattle kraken": "SEA",
    "st louis blues": "STL",
    "tampa bay lightning": "TBL",
    "toronto maple leafs": "TOR",
    "utah hockey club": "UTA",
    "utah mammoth": "UTA",
    "vancouver canucks": "VAN",
    "vegas golden knights": "VGK",
    "washington capitals": "WSH",
    "winnipeg jets": "WPG",
}


def api_base() -> str:
    return os.environ.get("VIDEO_PULL_BASE", "http://127.0.0.1:8000").rstrip("/")


def job_key(page: int, index: int) -> str:
    return f"p{int(page)}i{int(index)}"


def parse_job_key(key: str) -> tuple[int, int]:
    m = re.fullmatch(r"p(\d+)i(\d+)(?:s(\d+))?", key.strip())
    if not m:
        raise ValueError(f"bad job key {key!r}")
    return int(m.group(1)), int(m.group(2))


def should_combine(n: int) -> bool:
    """More than one clip is one game and should be concatenated."""
    return n > 1


def segment_windows(duration: float, segment_s: int) -> list[tuple[int, int]]:
    """Contiguous [start, end) windows that cover a full game."""
    d = int(math.ceil(float(duration)))
    if d <= 0:
        return []
    step = max(1, int(segment_s))
    if d <= step:
        return [(0, d)]
    out = []
    s = 0
    while s < d:
        e = min(d, s + step)
        out.append((s, e))
        s = e
    return out


def clip_windows(start: float, end: float, segment_s: int) -> list[tuple[int, int]]:
    """Split one requested window into model clips of at most segment_s seconds.

    A full NHL period is longer than one GitHub model job can finish reliably.
    The 10-minute window 300-900 finished once in about 69 minutes, and a later
    retry of that same window was cancelled by the runner mid-calibration.
    """
    a = int(math.floor(float(start)))
    b = int(math.ceil(float(end)))
    if b <= a:
        return []
    step = max(1, int(segment_s))
    out = []
    s = a
    while s < b:
        e = min(b, s + step)
        out.append((s, e))
        s = e
    return out


def choose_segment_seconds(durations: list[float], cap: int = MAX_JOBS, target: int = TARGET_SEGMENT) -> int:
    """Length of each model clip. Grows so the full slate still fits in one Actions matrix."""
    clean = [float(d) for d in durations if d and d > 0]
    if not clean:
        return target
    seg = max(60, int(target))

    def count(step: int) -> int:
        return sum(max(1, math.ceil(d / step)) for d in clean)

    while count(seg) > cap and seg < 3600:
        seg += 300
    return seg


def _num(value: float) -> str:
    f = float(value)
    return str(int(f)) if f.is_integer() else str(f)


def download_query(
    url: str,
    index: int | None = None,
    quality: str = "480",
    start: float | None = None,
    end: float | None = None,
    page: int = 1,
    q: str | None = None,
    live_only: bool = False,
) -> dict[str, str]:
    """Query params for GET /download. A resolved video URL needs no index/page/q."""
    params = {"url": url, "quality": str(quality)}
    if index is not None:
        params["index"] = str(int(index))
    if int(page) != 1:
        params["page"] = str(int(page))
    if q:
        params["q"] = q
    if start is not None:
        params["start"] = _num(start)
    if end is not None:
        params["end"] = _num(end)
    if live_only:
        params["live_only"] = "1"
    return params


def abbrev(name: str) -> str:
    key = " ".join(name.lower().replace(".", "").split())
    return _TEAMS.get(key, "")


def teams_from_title(title: str) -> tuple[str, str]:
    """Broadcast title 'Away @ Home - ...' → (home abbrev, away abbrev)."""
    head = title.split(" - ", 1)[0].strip()
    if " @ " not in head:
        return "HOME", "AWAY"
    away_name, home_name = head.split(" @ ", 1)
    return abbrev(home_name) or "HOME", abbrev(away_name) or "AWAY"


# URL-slug form of each team name, e.g. "montreal-canadiens" -> "MTL".
# Used when the listing title is degenerate (".", "") but the q slug
# still encodes both teams in 'Away-Home-...' order.
_SLUG_TEAMS = {
    "-".join(name.split()): a for name, a in _TEAMS.items()
}


def teams_from_slug(q: str) -> tuple[str, str] | None:
    """Extract (home, away) abbrevs from a hockeyreplays URL slug.

    The slug preserves title order: '<away>-<home>-nhl-regular-season-...'.
    Returns None unless exactly two distinct team slugs are found, so
    ambiguous slugs fall back to teams_from_title defaults instead of
    guessing wrong.
    """
    hits = []
    for slug, a in _SLUG_TEAMS.items():
        m = re.search(r"(?<![a-z0-9])" + re.escape(slug) + r"(?![a-z0-9])", q)
        if m:
            hits.append((m.start(), a))
    if len({a for _, a in hits}) != 2:
        return None
    hits.sort()
    away, home = hits[0][1], hits[1][1]
    return (home, away) if home != away else None


def _get_json(url: str, retries: int = 3, timeout: float = 60.0) -> dict:
    req = urllib.request.Request(url, headers={"User-Agent": "nhl-10k-qc"})
    last: Exception | None = None
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return json.loads(r.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            detail = ""
            try:
                detail = e.read().decode("utf-8", errors="replace").strip()
            except Exception:
                detail = ""
            if detail:
                e = urllib.error.HTTPError(
                    e.url, e.code, f"{e.reason}: {detail[:500]}", e.headers, None
                )
            # 4xx (except 429) are deterministic — don't waste retries on 404/400.
            if 400 <= e.code < 500 and e.code != 429:
                raise
            last = e
            if attempt + 1 < retries:
                time.sleep(2 * (attempt + 1))
        except Exception as e:  # transient upstream 502/timeout — back off and retry
            last = e
            if attempt + 1 < retries:
                time.sleep(2 * (attempt + 1))
    raise last if last else RuntimeError(f"GET {url} failed")


def links(share_url: str, page: int = 1, q: str | None = None,
          retries: int = 3, timeout: float = 60.0) -> dict:
    params = {"url": share_url, "page": str(int(page))}
    if q:
        params["q"] = q
    return _get_json(f"{api_base()}/links?{urllib.parse.urlencode(params)}",
                     retries=retries, timeout=timeout)


def _api_up(base: str) -> bool:
    try:
        with urllib.request.urlopen(base + "/", timeout=2) as r:
            return r.status == 200
    except Exception:
        return False


def ensure_api() -> None:
    base = api_base()
    if _api_up(base):
        return
    host = urllib.parse.urlparse(base).hostname or ""
    if host not in {"127.0.0.1", "localhost"}:
        raise SystemExit(f"video-pull api is not reachable at {base}")
    port = urllib.parse.urlparse(base).port or 80
    app_dir = ROOT / "video_pull"
    if not (app_dir / "app.py").is_file():
        raise SystemExit(f"missing {app_dir / 'app.py'}")
    log_path = Path(os.environ.get("VIDEO_PULL_LOG", "/tmp/video_pull_api.log"))
    print(f"starting video-pull api on {base}", file=sys.stderr, flush=True)
    log_f = open(log_path, "w")
    proc = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "app:app", "--host", host, "--port", str(port)],
        cwd=str(app_dir),
        stdout=log_f,
        stderr=subprocess.STDOUT,
    )
    for _ in range(40):
        if _api_up(base):
            return
        if proc.poll() is not None:
            err = log_path.read_text(errors="ignore")[-600:]
            raise SystemExit(f"video-pull api exited: {err}")
        time.sleep(0.25)
    raise SystemExit(f"video-pull api did not start; see {log_path}")


def fetch_jobs(share_url: str, page: str, q: str | None) -> list[dict]:
    ensure_api()
    if str(page) == "all":
        first = links(share_url, 1, q)
        linked = [int(p) for p in (first.get("pages_available") or []) if int(p) != 1]
        # the API fills pagination gaps via its URL template, so iterate the
        # full range up to the last linked page instead of only linked pages
        last = max(linked) if linked else 1
        bodies = [(p, links(share_url, p, q)) for p in range(2, last + 1)]
        bodies.insert(0, (1, first))
    else:
        bodies = [(int(page), links(share_url, int(page), q))]
    jobs = []
    for p, body in bodies:
        for i, item in enumerate(body.get("links") or []):
            jobs.append({
                "key": job_key(p, i),
                "title": str(item.get("title") or ""),
                "page": p,
                "index": i,
            })
    return jobs


def probe(share_url: str, index: int, page: int, q: str | None,
          retries: int = 3, timeout: float = 60.0) -> dict:
    params = {"url": share_url, "index": str(int(index)), "page": str(int(page))}
    if q:
        params["q"] = q
    return _get_json(f"{api_base()}/probe?{urllib.parse.urlencode(params)}",
                     retries=retries, timeout=timeout)


def build_plan(
    share_url: str,
    page: str,
    index: int | None,
    q: str | None,
    full: bool,
    start: float | None,
    end: float | None,
    segment_s: int,
) -> dict:
    """One entry per model clip, plus the game keys those clips combine back into."""
    jobs = fetch_jobs(share_url, page, q)
    if index is not None:
        jobs = [j for j in jobs if j["index"] == int(index)]
    if not jobs:
        return {"segment_seconds": segment_s, "segments": [], "games": []}
    for j in jobs:
        meta = probe(share_url, j["index"], j["page"], q)
        j["duration"] = float(meta.get("duration") or 0)
        j["parts"] = len(meta.get("parts") or []) or 1
        # resolved at plan time so model jobs never re-hit the listing page —
        # a transient 502 on /links was killing whole segments last run
        j["source"] = meta.get("video_source") or ""
        j["page_url"] = meta.get("page_url") or ""
        if "@" not in j["title"]:
            print(
                f"WARNING {j['key']}: title {j['title']!r} lacks 'Away @ Home' — "
                "wrong link resolved; check share_url/q/index",
                file=sys.stderr, flush=True,
            )
        if j["source"] and j["source"] == j["page_url"]:
            print(
                f"WARNING {j['key']}: video_source equals page_url — "
                "video may not have resolved to an embed",
                file=sys.stderr, flush=True,
            )
        print(
            f"{j['key']} {j['duration']:.0f}s parts={j['parts']} {j['title']}",
            file=sys.stderr,
            flush=True,
        )
    seg_s = choose_segment_seconds([j["duration"] for j in jobs], target=segment_s) if full else segment_s
    if full and seg_s != segment_s:
        print(f"segment {segment_s}s -> {seg_s}s to stay within {MAX_JOBS} jobs", file=sys.stderr)
    segments = []
    games = []
    for j in jobs:
        home, away = teams_from_title(j["title"])
        if full and j["duration"] > 0:
            windows = segment_windows(j["duration"], seg_s)
        elif start is not None or end is not None:
            a = 0.0 if start is None else float(start)
            b = float(j["duration"]) if end is None and j["duration"] > 0 else end
            if b is None:
                windows = [(start, end)]
            elif float(b) - float(a) > float(seg_s):
                windows = clip_windows(a, b, seg_s)
            else:
                windows = [(start, end)]
        elif j["duration"] > 0:
            windows = segment_windows(j["duration"], seg_s)
        else:
            windows = [(None, None)]
        keys = []
        for n, (a, b) in enumerate(windows):
            sk = f"{j['key']}s{n:02d}"
            segments.append({
                "key": sk,
                "start": -1 if a is None else int(a),
                "end": -1 if b is None else int(b),
                "source": j.get("source") or "",
                "page_url": j.get("page_url") or "",
                "title": j["title"],
                "home": home,
                "away": away,
            })
            keys.append(sk)
        games.append({
            "key": j["key"],
            "segments": keys,
            "title": j["title"],
            "parts": j["parts"],
            "home": home,
            "away": away,
        })
    if len(segments) > MAX_JOBS:
        print(f"{len(segments)} segments; keeping {MAX_JOBS}", file=sys.stderr)
        segments = segments[:MAX_JOBS]
        keep = {s["key"] for s in segments}
        for g in games:
            g["segments"] = [k for k in g["segments"] if k in keep]
        games = [g for g in games if g["segments"]]
    return {"segment_seconds": seg_s, "segments": segments, "games": games}


def concat_outputs(paths: list[Path], dest: Path) -> None:
    """Copy a single full-game file. Concatenate when the game was rendered as clips."""
    if not paths:
        raise SystemExit("no clips to combine")
    dest.parent.mkdir(parents=True, exist_ok=True)
    if not should_combine(len(paths)):
        shutil.copy(paths[0], dest)
        return
    lst = dest.with_suffix(".concat.txt")
    lines = []
    for p in paths:
        escaped = str(p.resolve()).replace("'", "'\\''")
        lines.append(f"file '{escaped}'")
    lst.write_text("\n".join(lines) + "\n")
    cmd = ["ffmpeg", "-y", "-v", "error", "-f", "concat", "-safe", "0", "-i", str(lst), "-c", "copy", str(dest)]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0 or not dest.exists() or dest.stat().st_size == 0:
        if dest.exists():
            dest.unlink()
        cmd = [
            "ffmpeg", "-y", "-v", "error", "-f", "concat", "-safe", "0", "-i", str(lst),
            "-c:v", "libx264", "-preset", "veryfast", "-c:a", "aac", "-pix_fmt", "yuv420p", str(dest),
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.returncode != 0 or not dest.exists() or dest.stat().st_size == 0:
            raise SystemExit(f"ffmpeg concat failed: {proc.stderr[-400:]}")


def combine_game(plan: dict, game_key: str, parts_dir: Path, out_dir: Path) -> Path:
    game = next((g for g in plan.get("games") or [] if g["key"] == game_key), None)
    if game is None:
        raise SystemExit(f"{game_key} is not in the plan")
    files = [p for p in parts_dir.rglob("*.mp4") if "concat" not in p.name]
    ordered = []
    for key in game["segments"]:
        hits = [p for p in files if p.name.startswith(key + "_")]
        if not hits:
            raise SystemExit(f"missing segment {key}")
        ordered.append(hits[0])
    out_dir.mkdir(parents=True, exist_ok=True)
    away = game.get("away") or "AWAY"
    home = game.get("home") or "HOME"
    dest = out_dir / f"{game_key}_{away}_at_{home}_full_overlay.mp4"
    concat_outputs(ordered, dest)
    if should_combine(len(ordered)):
        print(f"combined {len(ordered)} clips -> {dest.name}", file=sys.stderr, flush=True)
    else:
        print(f"full game is one file -> {dest.name}", file=sys.stderr, flush=True)
    return dest


def _download(params: dict[str, str], dest: Path, retries: int = 3) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    url = f"{api_base()}/download?{urllib.parse.urlencode(params)}"
    last: Exception | None = None
    for attempt in range(retries):
        print(f"GET {url} (attempt {attempt + 1})", file=sys.stderr, flush=True)
        req = urllib.request.Request(url, headers={"User-Agent": "nhl-10k-qc"})
        try:
            with urllib.request.urlopen(req, timeout=900) as r, open(dest, "wb") as f:
                shutil.copyfileobj(r, f)
            if dest.stat().st_size >= 50_000:
                return
            last = RuntimeError(f"download too small ({dest.stat().st_size} bytes)")
        except urllib.error.HTTPError as e:
            detail = ""
            try:
                detail = e.read().decode("utf-8", errors="replace").strip()
            except Exception:
                detail = ""
            last = RuntimeError(f"HTTP {e.code}: {detail[:500] or e.reason}")
        except Exception as e:
            last = e
        if dest.exists():
            dest.unlink()
        time.sleep(5 * (attempt + 1))
    raise SystemExit(f"download failed after {retries} attempts: {last}")


def render_job(
    share_url: str,
    key: str,
    quality: str,
    start: float | None,
    end: float | None,
    q: str | None,
    video_url: str = "",
    title: str = "",
    home: str = "",
    away: str = "",
) -> Path:
    page, index = parse_job_key(key)
    ensure_api()
    # live_only drops intermissions/pregame/non-game spans at the API cut —
    # dead time can never produce events, so it is pure render waste.
    live_only = os.environ.get("LIVE_ONLY", "1") == "1"
    if video_url:
        # plan-baked resolved URL: no listing lookup, immune to /links flakes
        item_title = title or key
        h, a = (home or "HOME"), (away or "HOME")
        dl_params = download_query(video_url, quality=quality, start=start,
                                   end=end, live_only=live_only)
    else:
        body = links(share_url, page, q)
        items = body.get("links") or []
        if index < 0 or index >= len(items):
            raise SystemExit(f"index {index} out of range on page {page} ({len(items)} videos)")
        item_title = str(items[index].get("title") or key)
        h, a = teams_from_title(item_title)
        dl_params = download_query(share_url, index, quality, start, end,
                                   page, q, live_only=live_only)
    work = Path(os.environ.get("GAME_VIDEO_WORKDIR", f"/tmp/game_videos/{key}"))
    work.mkdir(parents=True, exist_ok=True)
    src = work / "source.mp4"
    if not (src.exists() and src.stat().st_size > 50_000):
        _download(dl_params, src)
    import cv2
    cap = cv2.VideoCapture(str(src))
    nframes = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    cap.release()
    if nframes < 8:
        raise SystemExit(f"no frames in {src}")
    out_dir = ROOT / "nhl_10k_qc_overlays"
    out_dir.mkdir(parents=True, exist_ok=True)
    window = "full" if start is None and end is None else f"{_num(start or 0)}-{_num(end) if end is not None else 'eof'}"
    out = out_dir / f"{key}_{a}_at_{h}_{window}_overlay.mp4"
    cache = work / "cache"
    print(f"{key} {a}@{h} frames={nframes} {item_title}", file=sys.stderr, flush=True)
    cmd = render_command(
        video=src,
        nframes=nframes,
        home=h,
        away=a,
        cache=cache,
        out=out,
        reuse=cache_ready(cache),
        stride=int(os.environ.get("QC_STRIDE", "4")),
        batch_size=int(os.environ.get("QC_BATCH", "1")),
        work_width=int(os.environ.get("QC_WORK_WIDTH", "960")),
    )
    cmd.append("--skip-sticks")
    # Same puck size as QC. Fast mode otherwise caps the puck net at 640.
    cmd += ["--puck-imgsz", "960", "--player-every", "1", "--puck-crop", "0"]
    env = dict(os.environ)
    env["HOCKEY_WEIGHTS_DIR"] = str(weights_dir())
    env["PYTHONUNBUFFERED"] = "1"
    rc = subprocess.run(cmd, cwd=str(ROOT), env=env).returncode
    if rc != 0 or not out.exists():
        raise SystemExit(f"render failed {key} rc={rc}")
    print(f"saved {out.name}", file=sys.stderr, flush=True)
    qc_dir = ROOT / "qc_events"
    qc_dir.mkdir(parents=True, exist_ok=True)
    for name in ("events.csv", "analytics.json", "goalie_stats.json"):
        src_f = cache / name
        if src_f.exists() and src_f.stat().st_size > 0:
            shutil.copy(src_f, qc_dir / f"{key}_{name}")
    return out


def main() -> None:
    import argparse
    ap = argparse.ArgumentParser(description="Run the model on game video from the video-pull API")
    ap.add_argument("--url", default=os.environ.get("VIDEO_PULL_URL", SHARE))
    ap.add_argument("--page", default="1", help="listing page, or 'all'")
    ap.add_argument("--index", type=int, default=None, help="one video on --page (with --list)")
    ap.add_argument("--only", default="", help="render this job key, e.g. p1i20")
    ap.add_argument("--list", action="store_true", help="print job keys as JSON and exit")
    ap.add_argument("--plan-out", default="", help="write the full-game segment plan JSON here")
    ap.add_argument("--full-game", action="store_true")
    ap.add_argument("--segment-seconds", type=int, default=TARGET_SEGMENT)
    ap.add_argument("--combine", default="", help="concat this game's rendered clips")
    ap.add_argument("--plan", default="", help="plan.json from --plan-out")
    ap.add_argument("--parts-dir", default="")
    ap.add_argument("--quality", default="480")
    ap.add_argument("--start", type=float, default=None)
    ap.add_argument("--end", type=float, default=None)
    ap.add_argument("--q", default=None)
    ap.add_argument("--video-url", default="", help="resolved video/embed URL from the plan (skips listing lookup)")
    ap.add_argument("--title", default="")
    ap.add_argument("--home", default="")
    ap.add_argument("--away", default="")
    args = ap.parse_args()
    q = args.q or None
    if args.combine:
        plan = json.loads(Path(args.plan).read_text())
        combine_game(plan, args.combine, Path(args.parts_dir), ROOT / "nhl_10k_qc_overlays")
        return
    if args.plan_out or args.list:
        plan = build_plan(
            args.url, args.page, args.index, q, args.full_game,
            args.start, args.end, args.segment_seconds,
        )
        if not plan["segments"]:
            print(f"no game videos for page {args.page}", file=sys.stderr)
            raise SystemExit(1)
        if args.plan_out:
            Path(args.plan_out).write_text(json.dumps(plan))
            print(
                f"plan games={len(plan['games'])} segments={len(plan['segments'])} "
                f"segment_s={plan['segment_seconds']}",
                file=sys.stderr,
                flush=True,
            )
        if args.list or not args.plan_out:
            json.dump([s["key"] for s in plan["segments"]], sys.stdout)
            sys.stdout.write("\n")
        return
    key = args.only
    if not key:
        if args.index is None:
            raise SystemExit("pass --only p1iNsMM, --plan-out, or --combine")
        key = job_key(int(args.page if args.page != "all" else 1), args.index)
    render_job(
        args.url, key, args.quality, args.start, args.end, q,
        video_url=args.video_url, title=args.title, home=args.home, away=args.away,
    )


if __name__ == "__main__":
    main()
