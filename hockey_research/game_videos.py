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
    m = re.fullmatch(r"p(\d+)i(\d+)", key.strip())
    if not m:
        raise ValueError(f"bad job key {key!r}")
    return int(m.group(1)), int(m.group(2))


def _num(value: float) -> str:
    f = float(value)
    return str(int(f)) if f.is_integer() else str(f)


def download_query(
    url: str,
    index: int,
    quality: str = "480",
    start: float | None = None,
    end: float | None = None,
    page: int = 1,
    q: str | None = None,
) -> dict[str, str]:
    """Query params for GET /download. Page 1 is omitted so the URL matches the API examples."""
    params = {"url": url, "index": str(int(index)), "quality": str(quality)}
    if int(page) != 1:
        params["page"] = str(int(page))
    if q:
        params["q"] = q
    if start is not None:
        params["start"] = _num(start)
    if end is not None:
        params["end"] = _num(end)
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


def _get_json(url: str) -> dict:
    req = urllib.request.Request(url, headers={"User-Agent": "nhl-10k-qc"})
    with urllib.request.urlopen(req, timeout=90) as r:
        return json.loads(r.read().decode("utf-8"))


def links(share_url: str, page: int = 1, q: str | None = None) -> dict:
    params = {"url": share_url, "page": str(int(page))}
    if q:
        params["q"] = q
    return _get_json(f"{api_base()}/links?{urllib.parse.urlencode(params)}")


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
        pages = [1] + [int(p) for p in (first.get("pages_available") or []) if int(p) != 1]
        bodies = [(1, first)]
        for p in pages[1:]:
            bodies.append((p, links(share_url, p, q)))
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


def _download(params: dict[str, str], dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    url = f"{api_base()}/download?{urllib.parse.urlencode(params)}"
    print(f"GET {url}", file=sys.stderr, flush=True)
    req = urllib.request.Request(url, headers={"User-Agent": "nhl-10k-qc"})
    with urllib.request.urlopen(req, timeout=900) as r, open(dest, "wb") as f:
        shutil.copyfileobj(r, f)
    if dest.stat().st_size < 50_000:
        raise SystemExit(f"download too small ({dest.stat().st_size} bytes)")


def render_job(
    share_url: str,
    key: str,
    quality: str,
    start: float | None,
    end: float | None,
    q: str | None,
) -> Path:
    page, index = parse_job_key(key)
    ensure_api()
    body = links(share_url, page, q)
    items = body.get("links") or []
    if index < 0 or index >= len(items):
        raise SystemExit(f"index {index} out of range on page {page} ({len(items)} videos)")
    title = str(items[index].get("title") or key)
    home, away = teams_from_title(title)
    work = Path(os.environ.get("GAME_VIDEO_WORKDIR", f"/tmp/game_videos/{key}"))
    work.mkdir(parents=True, exist_ok=True)
    src = work / "source.mp4"
    if not (src.exists() and src.stat().st_size > 50_000):
        _download(
            download_query(share_url, index, quality, start, end, page, q),
            src,
        )
    import cv2
    cap = cv2.VideoCapture(str(src))
    nframes = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    cap.release()
    if nframes < 8:
        raise SystemExit(f"no frames in {src}")
    out_dir = ROOT / "nhl_10k_qc_overlays"
    out_dir.mkdir(parents=True, exist_ok=True)
    window = "full" if start is None and end is None else f"{_num(start or 0)}-{_num(end) if end is not None else 'eof'}"
    out = out_dir / f"{key}_{away}_at_{home}_{window}_overlay.mp4"
    cache = work / "cache"
    print(f"{key} {away}@{home} frames={nframes} {title}", file=sys.stderr, flush=True)
    cmd = render_command(
        video=src,
        nframes=nframes,
        home=home,
        away=away,
        cache=cache,
        out=out,
        reuse=cache_ready(cache),
    )
    env = dict(os.environ)
    env["HOCKEY_WEIGHTS_DIR"] = str(weights_dir())
    env["PYTHONUNBUFFERED"] = "1"
    rc = subprocess.run(cmd, cwd=str(ROOT), env=env).returncode
    if rc != 0 or not out.exists():
        raise SystemExit(f"render failed {key} rc={rc}")
    print(f"saved {out.name}", file=sys.stderr, flush=True)
    return out


def main() -> None:
    import argparse
    ap = argparse.ArgumentParser(description="Run the model on game video from the video-pull API")
    ap.add_argument("--url", default=os.environ.get("VIDEO_PULL_URL", SHARE))
    ap.add_argument("--page", default="1", help="listing page, or 'all'")
    ap.add_argument("--index", type=int, default=None, help="one video on --page (with --list)")
    ap.add_argument("--only", default="", help="render this job key, e.g. p1i20")
    ap.add_argument("--list", action="store_true", help="print job keys as JSON and exit")
    ap.add_argument("--quality", default="480")
    ap.add_argument("--start", type=float, default=None)
    ap.add_argument("--end", type=float, default=None)
    ap.add_argument("--q", default=None)
    args = ap.parse_args()
    q = args.q or None
    if args.list:
        jobs = fetch_jobs(args.url, args.page, q)
        if args.index is not None:
            jobs = [j for j in jobs if j["index"] == args.index]
        if len(jobs) > MAX_JOBS:
            print(
                f"listing has {len(jobs)} videos; Actions runs the first {MAX_JOBS}",
                file=sys.stderr,
            )
            jobs = jobs[:MAX_JOBS]
        if not jobs:
            print(f"no game videos for page {args.page}", file=sys.stderr)
            raise SystemExit(1)
        json.dump([j["key"] for j in jobs], sys.stdout)
        sys.stdout.write("\n")
        return
    key = args.only
    if not key:
        if args.index is None:
            raise SystemExit("pass --only p1iN or --list")
        key = job_key(int(args.page if args.page != "all" else 1), args.index)
    render_job(args.url, key, args.quality, args.start, args.end, q)


if __name__ == "__main__":
    main()
