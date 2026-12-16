#!/usr/bin/env python3
"""Burn the broadcast overlay onto every goal highlight in one NHL game.

    python -m hockey_research.overlay_goals 2026020540

Reads the play-by-play, downloads each goal's MP4, and renders the full
highlight at a 960px working width so the clip stays in memory. A finished
cache is reused, so a second run only re-encodes.
"""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
UA = {"User-Agent": "Mozilla/5.0", "Referer": "https://www.nhl.com/", "Origin": "https://www.nhl.com"}


def weights_dir() -> Path:
    env = os.environ.get("HOCKEY_WEIGHTS_DIR")
    if env:
        return Path(env).expanduser()
    sib = ROOT.parent / "weights" / "hockey"
    if (sib / "yolo_ultralytics").is_dir():
        return sib
    return ROOT


def _get(url: str, headers: dict | None = None, timeout: int = 30) -> dict:
    h = dict(UA)
    if headers:
        h.update(headers)
    req = urllib.request.Request(url, headers=h)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def goal_rows(pbp: dict) -> list[dict]:
    """One row per goal that has a broadcast highlight clip."""
    home = str(pbp.get("homeTeam", {}).get("abbrev") or "HOME")
    away = str(pbp.get("awayTeam", {}).get("abbrev") or "AWAY")
    rows = []
    for play in pbp.get("plays") or []:
        if play.get("typeDescKey") != "goal":
            continue
        det = play.get("details") if isinstance(play.get("details"), dict) else {}
        cid = det.get("highlightClip")
        if not cid:
            continue
        period = (play.get("periodDescriptor") or {}).get("number") or 0
        clock = str(play.get("timeInPeriod") or "")
        rows.append({
            "clip_id": int(cid),
            "event_id": int(play.get("eventId") or 0),
            "period": int(period),
            "clock": clock,
            "home": home,
            "away": away,
        })
    return rows


def policy_key() -> str:
    js = urllib.request.urlopen(
        urllib.request.Request(
            "https://players.brightcove.net/6415718365001/EXtG1xJ7H_default/index.min.js",
            headers=UA,
        ),
        timeout=20,
    ).read().decode("utf-8", "ignore")
    m = re.search(r'policyKey:"([^"]+)"', js)
    if not m:
        raise RuntimeError("brightcove policyKey missing")
    return m.group(1)


def resolve_mp4(clip_id: int, pk: str) -> str | None:
    meta = _get(
        f"https://edge.api.brightcove.com/playback/v1/accounts/6415718365001/videos/{clip_id}",
        headers={"Accept": f"application/json;pk={pk}"},
    )
    mp4s = [
        s for s in meta.get("sources", [])
        if s.get("container") == "MP4" and str(s.get("src", "")).startswith("https://")
    ]
    if not mp4s:
        return None
    mp4s.sort(key=lambda s: abs(int(s.get("width") or 1280) - 1280))
    return mp4s[0]["src"]


def download(clip_id: int, pk: str, dst: Path) -> bool:
    if dst.exists() and dst.stat().st_size > 50_000:
        return True
    url = resolve_mp4(clip_id, pk)
    if not url:
        return False
    dst.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(url, headers=UA)
    with urllib.request.urlopen(req, timeout=120) as r, open(dst, "wb") as f:
        shutil.copyfileobj(r, f)
    return dst.exists() and dst.stat().st_size > 50_000


def cache_ready(cache: Path) -> bool:
    need = ("players.csv", "pucks.csv", "homographies.npz", "meta.json")
    return all((cache / n).exists() and (cache / n).stat().st_size > 40 for n in need)


def render_command(
    *,
    video: Path,
    nframes: int,
    home: str,
    away: str,
    cache: Path,
    out: Path,
    work_width: int = 960,
    stride: int = 2,
    batch_size: int = 2,
    reuse: bool = False,
) -> list[str]:
    cmd = [
        sys.executable, "-m", "hockey_research.render_nhl_broadcast",
        "--video", str(video),
        "--start", "0",
        "--end", str(max(1, int(nframes))),
        "--stride", str(stride),
        "--batch-size", str(batch_size),
        "--fast",
        "--work-width", str(work_width),
        "--home", home,
        "--away", away,
        "--cache-dir", str(cache),
        "--out-width", "0",
        "--out", str(out),
    ]
    if reuse:
        cmd.append("--reuse-cache")
    return cmd


def _frame_count(video: Path) -> int:
    import cv2
    cap = cv2.VideoCapture(str(video))
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    cap.release()
    return n


def _slug(clock: str) -> str:
    return clock.replace(":", "") or "0000"


def main() -> None:
    import argparse
    ap = argparse.ArgumentParser(description="Overlay every goal highlight in an NHL game")
    ap.add_argument("game_id", type=int)
    ap.add_argument("--list", action="store_true", help="Print highlight clip ids as JSON and exit")
    ap.add_argument("--clip", type=int, default=0, help="Render only this highlight clip id")
    args = ap.parse_args()
    game_id = int(args.game_id)
    pbp = _get(f"https://api-web.nhle.com/v1/gamecenter/{game_id}/play-by-play")
    rows = goal_rows(pbp)
    if args.list:
        json.dump([r["clip_id"] for r in rows], sys.stdout)
        sys.stdout.write("\n")
        if not rows:
            raise SystemExit(f"no goal highlights for {game_id}")
        return
    if args.clip:
        rows = [r for r in rows if r["clip_id"] == args.clip]
        if not rows:
            raise SystemExit(f"clip {args.clip} is not a goal highlight in {game_id}")
    if not rows:
        raise SystemExit(f"no goal highlights for {game_id}")

    out_dir = ROOT / "nhl_10k_qc_overlays"
    work = Path(os.environ.get("GOAL_OVERLAY_WORKDIR", f"/tmp/goal_overlays/{game_id}"))
    out_dir.mkdir(parents=True, exist_ok=True)
    work.mkdir(parents=True, exist_ok=True)
    home, away = rows[0]["home"], rows[0]["away"]
    print(f"{away}@{home} {game_id} goals={len(rows)}", flush=True)
    pk = policy_key()
    wdir = weights_dir()
    env = dict(os.environ)
    env["HOCKEY_WEIGHTS_DIR"] = str(wdir)
    env["PYTHONUNBUFFERED"] = "1"

    ok = 0
    for i, row in enumerate(rows, 1):
        cid = row["clip_id"]
        clip_dir = work / str(cid)
        clip_dir.mkdir(parents=True, exist_ok=True)
        src = clip_dir / "source.mp4"
        name = f"{game_id}_P{row['period']}_{_slug(row['clock'])}_{cid}_overlay.mp4"
        out = out_dir / name
        print(f"[{i}/{len(rows)}] P{row['period']} {row['clock']} {cid}", flush=True)
        if not download(cid, pk, src):
            print(f"  download failed {cid}", flush=True)
            continue
        nframes = _frame_count(src)
        if nframes < 8:
            print(f"  no frames {cid}", flush=True)
            continue
        cache = clip_dir / "cache"
        cmd = render_command(
            video=src, nframes=nframes, home=home, away=away,
            cache=cache, out=out, reuse=cache_ready(cache),
        )
        rc = subprocess.run(cmd, cwd=str(ROOT), env=env).returncode
        if rc == 0 and out.exists():
            ok += 1
            print(f"  saved {out.name}", flush=True)
        else:
            print(f"  render failed {cid} rc={rc}", flush=True)
    print(f"OVERLAYS {ok}/{len(rows)} → {out_dir}", flush=True)
    if ok != len(rows):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
