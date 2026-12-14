#!/usr/bin/env python3
"""Run a few NHL highlight clips with full render; keep cache+overlay for play-log QC."""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(os.environ.get("HOCKEY_ROOT", "/Users/emilyfehr8/CascadeProjects/weights/hockey"))
PKG = ROOT
sys.path.insert(0, str(ROOT / "hockey_research"))
import events as EV  # noqa: E402
from render_modern import _format_event_editorial  # noqa: E402

QC = Path(os.environ.get("HOCKEY_QC_DIR", str(ROOT / "runs" / "nhl_10k_qc")))
QC.mkdir(parents=True, exist_ok=True)
N_CLIPS = int(os.environ.get("QC_N_CLIPS", "3"))
MAX_CLIP_SEC = float(os.environ.get("MAX_CLIP_SEC", "20"))
OUT_W = int(os.environ.get("QC_OUT_WIDTH", "1280"))

UA = {"User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36"}


def get_json(url: str, headers: dict | None = None, timeout: int = 20) -> dict:
    h = dict(UA)
    if headers:
        h.update(headers)
    req = urllib.request.Request(url, headers=h)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def policy_key() -> str:
    js = urllib.request.urlopen(
        urllib.request.Request(
            "https://players.brightcove.net/6415718365001/EXtG1xJ7H_default/index.min.js",
            headers=UA,
        ),
        timeout=20,
    ).read().decode("utf-8", "ignore")
    m = re.search(r'policyKey:"([^"]+)"', js)
    assert m, "no policyKey"
    return m.group(1)


def resolve_mp4(clip_id: int, pk: str) -> str | None:
    meta = get_json(
        f"https://edge.api.brightcove.com/playback/v1/accounts/6415718365001/videos/{clip_id}",
        headers={"Accept": f"application/json;pk={pk}"},
    )
    mp4s = [
        s for s in meta.get("sources", [])
        if s.get("container") == "MP4" and str(s.get("src", "")).startswith("https://")
    ]
    if not mp4s:
        return None
    mp4s.sort(key=lambda s: abs(int(s.get("width", 1280) or 1280) - 1280))
    return mp4s[0]["src"]


def download(clip_id: int, pk: str, dst: Path) -> bool:
    url = resolve_mp4(clip_id, pk)
    if not url:
        return False
    req = urllib.request.Request(url, headers=UA)
    with urllib.request.urlopen(req, timeout=60) as r, open(dst, "wb") as f:
        shutil.copyfileobj(r, f)
    return dst.exists() and dst.stat().st_size > 50_000


def pick_clips(n: int):
    """Prefer GOAL highlight clips with clear NHL typeDescKey."""
    out = []
    for gid in [2025020001 + i for i in range(40)]:
        try:
            pbp = get_json(f"https://api-web.nhle.com/v1/gamecenter/{gid}/play-by-play")
        except Exception:
            continue
        home = str(pbp.get("homeTeam", {}).get("abbrev", "HOME"))
        away = str(pbp.get("awayTeam", {}).get("abbrev", "AWAY"))
        for play in pbp.get("plays", []):
            det = play.get("details") if isinstance(play.get("details"), dict) else {}
            cid = det.get("highlightClip")
            if not cid:
                continue
            typ = str(play.get("typeDescKey") or "")
            row = {
                "game_id": gid,
                "clip_id": int(cid),
                "home": home,
                "away": away,
                "nhl_type": typ,
                "period": play.get("periodDescriptor", {}).get("number"),
                "time": play.get("timeInPeriod"),
                "x": det.get("xCoord"),
                "y": det.get("yCoord"),
                "zone": det.get("zoneCode"),
                "shotType": det.get("shotType"),
            }
            # Prefer goals / shots first
            pri = 0 if typ == "goal" else (1 if typ == "shot-on-goal" else 2)
            out.append((pri, row))
        if len(out) >= n * 4:
            break
    out.sort(key=lambda t: t[0])
    seen = set()
    picked = []
    for _, row in out:
        if row["clip_id"] in seen:
            continue
        seen.add(row["clip_id"])
        picked.append(row)
        if len(picked) >= n:
            break
    return picked


def playlog_lines(ev):
    lines = []
    for _, er in ev.sort_values("t").iterrows():
        team, title, stat = _format_event_editorial(er)
        lines.append({
            "t": round(float(er["t"]), 3),
            "frame": int(er["frame"]),
            "event": er["event"],
            "subtype": er.get("subtype"),
            "team": team or er.get("team"),
            "playlog": f"{team} | {title}" + (f" | {stat}" if stat else ""),
            "meta": er.get("meta"),
        })
    return lines


def main():
    import cv2
    import pandas as pd
    import torch

    pk = policy_key()
    clips = pick_clips(N_CLIPS)
    assert clips, "no clips"
    (QC / "selection.json").write_text(json.dumps(clips, indent=2))
    print(f"[qc] selected {len(clips)} clips → {QC}", flush=True)

    bs = "4" if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available() else "2"
    reports = []

    for i, c in enumerate(clips, 1):
        cid = c["clip_id"]
        gid = c["game_id"]
        home, away = c["home"], c["away"]
        clip_dir = QC / f"{away}_at_{home}_{cid}"
        if clip_dir.exists():
            shutil.rmtree(clip_dir)
        clip_dir.mkdir(parents=True)
        mp4 = clip_dir / "source.mp4"
        print(f"[qc] {i}/{len(clips)} dl {cid} ({c['nhl_type']} P{c['period']} {c['time']})", flush=True)
        if not download(cid, pk, mp4):
            reports.append({**c, "status": "dl_fail"})
            continue

        cap = cv2.VideoCapture(str(mp4))
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 60.0)
        nframes = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        cap.release()
        end = min(nframes - 1, int(fps * MAX_CLIP_SEC)) if MAX_CLIP_SEC > 0 else max(0, nframes - 1)
        cache = clip_dir / "cache"
        out_mp4 = clip_dir / "overlay.mp4"
        # CPU runners: skip overlay encode (play-log QC only needs events/analytics).
        skip_render = os.environ.get("QC_SKIP_RENDER", "1").strip() not in ("0", "false", "False")
        timeout_s = float(os.environ.get("CLIP_TIMEOUT_SEC", "1500"))
        cmd = [
            sys.executable,
            str(PKG / "hockey_research" / "render_nhl_broadcast.py"),
            "--video", str(mp4),
            "--start", "0",
            "--end", str(end),
            "--stride", "2",
            "--batch-size", bs,
            "--home", home,
            "--away", away,
            "--cache-dir", str(cache),
            "--out", str(out_mp4),
            "--out-width", str(OUT_W),
            "--fast",
        ]
        if skip_render:
            cmd.append("--skip-render")
        env = dict(os.environ)
        env["HOCKEY_WEIGHTS_DIR"] = str(ROOT)
        t0 = time.time()
        try:
            res = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=timeout_s)
            timed_out = False
        except subprocess.TimeoutExpired as e:
            timed_out = True
            res = subprocess.CompletedProcess(cmd, 124, e.stdout or "", (e.stderr or "") + f"\nTimeoutExpired after {timeout_s}s")
        elapsed = round(time.time() - t0, 1)
        overlay_ok = (not skip_render) and res.returncode == 0 and out_mp4.exists()
        if res.returncode != 0 or timed_out:
            tail = (res.stderr or res.stdout or "").strip().splitlines()[-8:]
            (clip_dir / "render_err.txt").write_text("\n".join(tail))
            # Detection may have finished before overlay encode / timeout.
            # Prefer salvaging events/playlog from cache over hard-failing the clip.
            cdirs_tmp = list(clip_dir.glob("*_cache")) + ([cache] if cache.exists() else [])
            cdir_tmp = next(
                (d for d in cdirs_tmp if (d / "events.csv").exists() or (d / "players_tracked.csv").exists()),
                None,
            )
            if cdir_tmp is None:
                print(f"[qc] FAIL {cid} ec={res.returncode} timeout={timed_out}", flush=True)
                reports.append({**c, "status": "timeout" if timed_out else "render_fail", "elapsed_s": elapsed})
                continue
            print(f"[qc] WARN {cid} ec={res.returncode} timeout={timed_out} — salvaging cache events", flush=True)

        # Prefer cache subdir if render nested it
        cdirs = list(clip_dir.glob("*_cache")) + ([cache] if cache.exists() else [])
        cdir = next((d for d in cdirs if (d / "events.csv").exists() or (d / "players_tracked.csv").exists()), cache)
        # Recompute events with current gates if events.csv missing / stale
        pl_f = cdir / "players_tracked.csv"
        if not pl_f.exists():
            pl_f = cdir / "players.csv"
        pk_f = cdir / "pucks.csv"
        pl = pd.read_csv(pl_f)
        pkr = pd.read_csv(pk_f)
        pks = EV.sanitize_puck_tracks(pkr, pl)
        ev = EV.detect_events(pl, pks)
        ev.to_csv(clip_dir / "events.csv", index=False)
        lines = playlog_lines(ev)
        (clip_dir / "playlog.json").write_text(json.dumps(lines, indent=2, default=str))

        analytics = {}
        aj = cdir / "analytics.json"
        if aj.exists():
            analytics = json.loads(aj.read_text())
            shutil.copy2(aj, clip_dir / "analytics.json")

        # Grab mid + last play-log frame stills
        if out_mp4.exists():
            cap = cv2.VideoCapture(str(out_mp4))
            ofps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
            for tag, tsec in [("mid", end / fps * 0.55), ("end", max(0.0, end / fps - 0.3))]:
                cap.set(cv2.CAP_PROP_POS_FRAMES, int(tsec * ofps))
                ok, frame = cap.read()
                if ok:
                    cv2.imwrite(str(clip_dir / f"still_{tag}.jpg"), frame)
            cap.release()

        status = "ok" if overlay_ok else "ok_no_overlay"
        print(f"[qc] {status.upper()} {cid} events={len(ev)} {elapsed}s nhl={c['nhl_type']}", flush=True)
        for ln in lines:
            print(f"    {ln['t']:6.2f}s  {ln['playlog']}", flush=True)
        reports.append({
            **c,
            "status": status,
            "elapsed_s": elapsed,
            "n_events": int(len(ev)),
            "playlog": lines,
            "overlay": str(out_mp4) if out_mp4.exists() else None,
            "analytics_teams": {
                tm: {k: analytics.get("teams", {}).get(tm, {}).get(k)
                     for k in ("goals", "shots", "sog", "zone_entries", "zone_exits", "xG")}
                for tm in ("HOME", "AWAY")
            } if analytics else {},
        })

    (QC / "qc_report.json").write_text(json.dumps(reports, indent=2, default=str))
    print(f"[qc] DONE → {QC / 'qc_report.json'}", flush=True)


if __name__ == "__main__":
    main()
