#!/usr/bin/env python3
"""Run a few NHL highlight clips; keep cache + play-log for QC.

First principles for CI/CPU:
- Never capture YOLO stdout/stderr in PIPE (pipe-buffer deadlock → false timeouts).
- Skip overlay encode on CPU (`QC_SKIP_RENDER=1`); play-log needs events/analytics only.
- Salvage players/pucks/events from cache if the child dies after writing them.
- Require every selected clip to succeed for a green QC report.
"""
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
# Goal highlights run ~45-52s with the goal anywhere in the window; a 20s
# cap truncates clips whose goal lands later (verified: res_map/puck data
# stop at exactly t=20s and GOAL_MISS clips show the goal beyond it).
MAX_CLIP_SEC = float(os.environ.get("MAX_CLIP_SEC", "60"))
OUT_W = int(os.environ.get("QC_OUT_WIDTH", "960"))
SKIP_RENDER = os.environ.get("QC_SKIP_RENDER", "1").strip() not in ("0", "false", "False")
TIMEOUT_S = float(os.environ.get("CLIP_TIMEOUT_SEC", "1800"))
STRIDE = int(os.environ.get("QC_STRIDE", "2"))
PLAYER_EVERY = int(os.environ.get("QC_PLAYER_EVERY", "1"))
PUCK_CROP = int(os.environ.get("QC_PUCK_CROP", "0"))
# CI matrix: every shard picks the same clips (shared QC_SEED) and runs clips[idx::total].
SHARD_IDX = int(os.environ.get("QC_SHARD_INDEX", "0"))
SHARD_TOTAL = max(1, int(os.environ.get("QC_SHARD_TOTAL", "1")))

UA = {"User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36"}


NET_RETRIES = int(os.environ.get("NET_RETRIES", "5"))


def with_retry(fn, *a, retries: int | None = None, base_s: float = 2.0, **kw):
    """Retry transient network failures (timeouts, resets, 5xx) with exponential backoff.

    Full-game run 51209489529 lost chunk 8 to one NHL API read timeout."""
    import urllib.error

    n = NET_RETRIES if retries is None else retries
    for i in range(n):
        try:
            return fn(*a, **kw)
        except urllib.error.HTTPError as e:
            if (e.code < 500 and e.code != 429) or i == n - 1:
                raise
        except (TimeoutError, ConnectionError, urllib.error.URLError, OSError):
            if i == n - 1:
                raise
        time.sleep(base_s * (2 ** i))


def _get_json_once(url: str, headers: dict | None, timeout: int) -> dict:
    h = dict(UA)
    if headers:
        h.update(headers)
    req = urllib.request.Request(url, headers=h)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def get_json(url: str, headers: dict | None = None, timeout: int = 20) -> dict:
    return with_retry(_get_json_once, url, headers, timeout)


def _fetch_text(url: str, timeout: int = 20) -> str:
    return urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=timeout).read().decode("utf-8", "ignore")


def policy_key() -> str:
    js = with_retry(_fetch_text, "https://players.brightcove.net/6415718365001/EXtG1xJ7H_default/index.min.js")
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

    def _dl():
        req = urllib.request.Request(url, headers=UA)
        with urllib.request.urlopen(req, timeout=60) as r, open(dst, "wb") as f:
            shutil.copyfileobj(r, f)

    with_retry(_dl)
    return dst.exists() and dst.stat().st_size > 50_000


def pick_clips(n: int):
    """Sample GOAL-preferred highlight clips across the candidate games.

    Selection is random per run (QC_SEED overrides for reproducibility) so a
    single permanently-failing clip cannot wedge CI red forever; misses still
    fail the run that samples them.
    """
    import random

    seed = os.environ.get("QC_SEED")
    rng = random.Random(int(seed)) if seed else random.Random()
    out = []
    for gid in [2025020001 + i for i in range(40)]:
        try:
            pbp = get_json(f"https://api-web.nhle.com/v1/gamecenter/{gid}/play-by-play")
        except Exception:
            continue
        home = str(pbp.get("homeTeam", {}).get("abbrev", "HOME"))
        away = str(pbp.get("awayTeam", {}).get("abbrev", "AWAY"))
        home_id = pbp.get("homeTeam", {}).get("id")
        away_id = pbp.get("awayTeam", {}).get("id")
        for play in pbp.get("plays", []):
            det = play.get("details") if isinstance(play.get("details"), dict) else {}
            cid = det.get("highlightClip")
            if not cid:
                continue
            typ = str(play.get("typeDescKey") or "")
            owner = det.get("eventOwnerTeamId")
            nhl_side = None
            if owner is not None and home_id is not None and away_id is not None:
                if int(owner) == int(home_id):
                    nhl_side = "HOME"
                elif int(owner) == int(away_id):
                    nhl_side = "AWAY"
            row = {
                "game_id": gid,
                "clip_id": int(cid),
                "home": home,
                "away": away,
                "nhl_type": typ,
                "nhl_side": nhl_side,
                "period": play.get("periodDescriptor", {}).get("number"),
                "time": play.get("timeInPeriod"),
                "x": det.get("xCoord"),
                "y": det.get("yCoord"),
                "zone": det.get("zoneCode"),
                "shotType": det.get("shotType"),
                "home_defending_side": play.get("homeTeamDefendingSide"),
            }
            pri = 0 if typ == "goal" else (1 if typ == "shot-on-goal" else 2)
            out.append((pri, row))
    out.sort(key=lambda t: (t[0], t[1]["clip_id"]))
    # Deduplicate by clip_id, preserving priority order
    seen = set()
    pool = []
    for _, row in out:
        if row["clip_id"] in seen:
            continue
        seen.add(row["clip_id"])
        pool.append(row)
    # Fill from best priority tier first; sample within/across tiers so each
    # run draws a different subset of the clip population.
    picked = []
    for pri in (0, 1, 2):
        tier = [r for r in pool if (0 if r["nhl_type"] == "goal" else (1 if r["nhl_type"] == "shot-on-goal" else 2)) == pri]
        need = n - len(picked)
        if need <= 0:
            break
        if len(tier) > need:
            tier = rng.sample(tier, need)
        picked.extend(tier)
    print(f"[qc] clip pool={len(pool)} seed={seed or 'random'}", flush=True)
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
            "team": team or None,
            "playlog": f"{team} | {title}" + (f" | {stat}" if stat else ""),
            "meta": er.get("meta"),
        })
    return lines


def find_cache(clip_dir: Path, cache: Path) -> Path | None:
    cdirs = list(clip_dir.glob("*_cache")) + ([cache] if cache.exists() else [])
    for d in cdirs:
        if (d / "players_tracked.csv").exists() or (d / "players.csv").exists():
            if (d / "pucks.csv").exists():
                return d
    return None


def choose_events(pipe_ev: Path, rebuild):
    """Pipeline events.csv is authoritative; rebuild only when it is missing/empty.

    The pipeline detects with a per-camera-segment attack map (broadcast cuts
    flip which net each team attacks); a global rebuild from tracked CSVs can't
    see segment boundaries and mis-credits goals (COL@LAK 6382243244112: same
    5 events, GOAL AWAY in pipeline vs HOME in rebuild; NHL: AWAY).
    """
    import pandas as pd

    if pipe_ev.exists() and pipe_ev.stat().st_size > 10:
        try:
            pev = pd.read_csv(pipe_ev)
            if len(pev):
                return pev
        except Exception:
            pass
    return rebuild()


def build_events_from_cache(cdir: Path, clip_dir: Path, home: str, away: str, end: int = 0):
    """Recompute events+analytics from tracked CSVs (authoritative vs live-filter)."""
    import pandas as pd
    import qc as QC

    pl_f = cdir / "players_tracked.csv"
    if not pl_f.exists():
        pl_f = cdir / "players.csv"
    pk_f = cdir / "pucks.csv"
    if not pl_f.exists() or not pk_f.exists():
        raise FileNotFoundError(f"missing players/pucks in {cdir}")
    pl = pd.read_csv(pl_f)
    pkr = pd.read_csv(pk_f)
    if len(pl) == 0 or len(pkr) == 0:
        raise ValueError(f"empty tracks players={len(pl)} pucks={len(pkr)}")
    pks = EV.sanitize_puck_tracks(pkr, pl)
    ev = choose_events(cdir / "events.csv", lambda: EV.detect_events(pl, pks))
    ev.to_csv(clip_dir / "events.csv", index=False)
    ev.to_csv(cdir / "events.csv", index=False)
    fps = 60.0
    if "t" in pl.columns and "frame" in pl.columns and len(pl):
        fr = pl["frame"].astype(float)
        tt = pl["t"].astype(float)
        dfps = (fr.max() - fr.min()) / max(tt.max() - tt.min(), 1e-6)
        if 20.0 <= dfps <= 120.0:
            fps = float(dfps)
    flags = QC.qc_clip(pl, pkr, pks, ev, game_id=None, clip_id=None)
    (clip_dir / "qc_flags.json").write_text(json.dumps(flags, indent=2, default=str))

    # Scorebug reconcile: the bug is part of the video, and full_game.py already
    # uses score_changes/reconcile_goals as goal truth in production. On clips
    # whose goal lives in uncalibrated footage this is the only signal that can
    # recover it. QC_SCOREBUG_RECONCILE=0 disables for pure-detection QC.
    extra: dict = {}
    if os.environ.get("QC_SCOREBUG_RECONCILE", "1") != "0":
        mp4 = clip_dir / "source.mp4"
        if mp4.exists():
            try:
                import scorebug as SB

                rows = SB.read_series(str(mp4), 0, int(end) or 10**9, home, away)
                changes = SB.score_changes(rows)
                # Clock-frozen windows = goal celebrations/replays. Events the
                # detector emits inside them are usually replay artifacts.
                freeze_windows = _clock_freeze_windows(rows)
                ev_sb, added = SB.reconcile_goals(ev, changes, rows, fps)
                sb_sum = {
                    "n_rows": len(rows), "n_changes": len(changes),
                    "freeze_windows": freeze_windows,
                    "changes": [{"t": round(c["t_change"], 1), "team": c["team"],
                                 "score": c["score"]} for c in changes],
                    "n_added": len(added),
                    "n_goals_before": int((ev["event"] == "GOAL").sum()) if len(ev) else 0,
                    "n_goals_after": int((ev_sb["event"] == "GOAL").sum()) if len(ev_sb) else 0,
                }
                (clip_dir / "scorebug_truth.json").write_text(json.dumps(sb_sum, indent=2, default=str))
                (cdir / "scorebug_truth.json").write_text(json.dumps(sb_sum, indent=2, default=str))
                extra["scorebug"] = sb_sum
                if added:
                    ev = ev_sb
                    flags = QC.qc_clip(pl, pkr, pks, ev, game_id=None, clip_id=None)
                    (clip_dir / "qc_flags.json").write_text(json.dumps(flags, indent=2, default=str))
                    ev.to_csv(clip_dir / "events.csv", index=False)
                    ev.to_csv(cdir / "events.csv", index=False)
                    print(f"[qc] scorebug: +{len(added)} GOAL rows "
                          f"({[c['team'] for c in changes]})", flush=True)
            except Exception as e:
                extra["scorebug"] = {"error": str(e)[:200]}
                print(f"[qc] SCOREBUG_SKIPPED: {e}", flush=True)

    # Optional LLM adjudication of borderline events (QC_ADJUDICATE=1).
    # Applied verdicts replace the play-log events; both flag sets are kept so
    # we can measure whether the AI layer helps or hurts.
    if os.environ.get("QC_ADJUDICATE", "0") not in ("", "0"):
        try:
            import adjudicate as ADJ

            ev_adj, adj = ADJ.adjudicate_events(ev, pl, pks)
            adj_sum = {k: adj.get(k) for k in (
                "backend", "model", "n_candidates", "n_missed_gaps", "n_calls",
                "n_verdicts", "n_reclassify", "n_drop", "n_add", "n_error",
                "n_changed",
            )}
            (clip_dir / "adjudication_report.json").write_text(json.dumps(adj, indent=2, default=str))
            (cdir / "adjudication_report.json").write_text(json.dumps(adj, indent=2, default=str))
            extra["adjudication"] = adj_sum
            if adj.get("n_changed"):
                ev_adj.to_csv(clip_dir / "events_adjudicated.csv", index=False)
                ev_adj.to_csv(cdir / "events_adjudicated.csv", index=False)
                flags_adj = QC.qc_clip(pl, pkr, pks, ev_adj, game_id=None, clip_id=None)
                (clip_dir / "qc_flags_adjudicated.json").write_text(json.dumps(flags_adj, indent=2, default=str))
                extra["adjudication"]["flags_before"] = len(flags)
                extra["adjudication"]["flags_after"] = len(flags_adj)
                ev, flags = ev_adj, flags_adj
                print(
                    f"[qc] adjudicate: {adj_sum['n_changed']} changes "
                    f"({adj_sum['n_reclassify']} reclass, {adj_sum['n_drop']} drop, "
                    f"{adj_sum.get('n_add', 0)} add) "
                    f"of {adj_sum['n_candidates']} borderline "
                    f"({adj_sum.get('n_missed_gaps', 0)} gaps)",
                    flush=True,
                )
            else:
                print(f"[qc] adjudicate: {adj_sum['n_candidates']} borderline, 0 applied", flush=True)
        except Exception as e:
            extra["adjudication"] = {"error": str(e)[:200]}
            print(f"[qc] ADJUDICATE_SKIPPED: {e}", flush=True)

    # Analytics reflect the FINAL event set (post scorebug/adjudication) —
    # computing it earlier left reconciled goals invisible to metrics.
    analytics = EV.compute_clip_analytics(pl, pks, ev, fps=fps, home_team=home, away_team=away)
    (clip_dir / "analytics.json").write_text(json.dumps(analytics, indent=2))
    (cdir / "analytics.json").write_text(json.dumps(analytics, indent=2))

    # Events emitted while the game clock is frozen are almost always replay
    # or celebration artifacts, not live play.
    fw = (extra.get("scorebug") or {}).get("freeze_windows") or []
    if fw and len(ev):
        stoppage = [
            r for _, r in ev.iterrows()
            if str(r.get("event", "")) not in ("GOAL",)
            and "synth=" not in str(r.get("meta", "") or "")
            and any(w[0] - 0.5 <= float(r.get("t", -1e9)) <= w[1] + 0.5 for w in fw)
        ]
        if stoppage:
            extra["stoppage_events"] = len(stoppage)
            flags = flags + [{
                "game_id": None, "clip_id": None,
                "check": "event_in_stoppage_window",
                "value": float(len(stoppage)), "threshold": 0.0,
                "severity": "warn",
                "note": f"{len(stoppage)} non-synth events inside clock-frozen "
                        f"(goal celebration/replay) windows — likely replay artifacts",
            }]
            (clip_dir / "qc_flags.json").write_text(json.dumps(flags, indent=2, default=str))
            print(f"[qc] stoppage: {len(stoppage)} events inside frozen-clock windows", flush=True)
    return ev, analytics, flags, extra


def _clock_freeze_windows(rows: list[dict], min_s: float = 3.0) -> list[list[float]]:
    """[t_start, t_end] spans where the broadcast clock holds constant >=min_s
    with ticking clock on both sides (goal celebration / replay windows)."""
    pts = [(float(r["t"]), r.get("clock")) for r in rows if r.get("clock") is not None]
    pts.sort()
    if len(pts) < 4:
        return []
    out = []
    i = 0
    while i < len(pts):
        c = pts[i][1]
        j = i
        while j + 1 < len(pts) and pts[j + 1][1] == c:
            j += 1
        if j > i and pts[j][0] - pts[i][0] >= min_s:
            # require clock actually ticked before and after (not clip edges)
            before = [p for p in pts[:i] if p[1] != c]
            after = [p for p in pts[j + 1:] if p[1] != c]
            if before and after:
                out.append([round(pts[i][0], 2), round(pts[j][0], 2)])
        i = j + 1
    return out


def run_render(cmd: list[str], env: dict, log_path: Path, timeout_s: float) -> tuple[int, bool]:
    """Run render with logs to file — never PIPE (avoids YOLO stderr deadlock)."""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with open(log_path, "w") as logf:
        proc = subprocess.Popen(cmd, env=env, stdout=logf, stderr=subprocess.STDOUT, text=True)
        t0 = time.time()
        next_hb = t0 + 60.0
        while True:
            try:
                return proc.wait(timeout=5.0), False
            except subprocess.TimeoutExpired:
                pass
            now = time.time()
            if now - t0 > timeout_s:
                proc.kill()
                proc.wait()
                logf.write(f"\nTimeoutExpired after {timeout_s}s\n")
                return 124, True
            if now >= next_hb:
                next_hb = now + 60.0
                print(f"[qc]   +{now - t0:5.0f}s {_heartbeat(proc.pid, log_path)}", flush=True)


def _heartbeat(pid: int, log_path: Path) -> str:
    """Stage + child RSS + swap + load: distinguishes slow inference from memory thrash."""
    parts = []
    try:
        last = [ln for ln in log_path.read_text(errors="ignore").splitlines() if ln.strip()]
        parts.append(f"stage={last[-1][:60]!r}" if last else "stage=-")
    except Exception:
        pass
    try:
        for ln in Path(f"/proc/{pid}/status").read_text().splitlines():
            if ln.startswith("VmRSS:"):
                parts.append(f"rss={int(ln.split()[1]) // 1024}MB")
        mi = {ln.split(":")[0]: int(ln.split()[1]) for ln in Path("/proc/meminfo").read_text().splitlines()}
        parts.append(f"avail={mi.get('MemAvailable', 0) // 1024}MB")
        parts.append(f"swap_used={(mi.get('SwapTotal', 0) - mi.get('SwapFree', 0)) // 1024}MB")
        parts.append(f"load={os.getloadavg()[0]:.1f}/{os.cpu_count()}")
    except Exception:
        pass
    return " ".join(parts)


def preflight() -> None:
    """Fail fast if weights/modules required by render are missing."""
    import importlib

    for mod in ("segmentation_processor", "rink", "events", "render_modern", "render_nhl_broadcast"):
        importlib.import_module(mod)
    w = Path(os.environ.get("HOCKEY_WEIGHTS_DIR", str(ROOT)))
    need = [
        w / "yolo_ultralytics" / "HockeyAI_model_weight.pt",
        w / "yolo_ultralytics" / "cvfh_segmentation.pt",
        w / "yolo_ultralytics" / "puck_det_v1.pt",
    ]
    missing = [str(p) for p in need if not p.exists()]
    assert not missing, f"missing weights: {missing}"
    print(f"[qc] preflight OK weights={w}", flush=True)


def main():
    import cv2
    import pandas as pd
    import torch

    preflight()
    pk = policy_key()
    clips = pick_clips(N_CLIPS)
    assert clips, "no clips"
    (QC / "selection.json").write_text(json.dumps(clips, indent=2))
    clips = clips[SHARD_IDX::SHARD_TOTAL]
    n_expected = len(clips)
    print(
        f"[qc] selected {len(clips)} clips → {QC} skip_render={SKIP_RENDER} timeout={TIMEOUT_S}s stride={STRIDE} player_every={PLAYER_EVERY} puck_crop={PUCK_CROP}",
        flush=True,
    )

    # CPU: keep batch small; CUDA can go higher
    if torch.cuda.is_available():
        bs = "8"
    elif getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        bs = "4"
    else:
        bs = "2"
    reports = []

    for i, c in enumerate(clips, 1):
        cid = c["clip_id"]
        home, away = c["home"], c["away"]
        clip_dir = QC / f"{away}_at_{home}_{cid}"
        if clip_dir.exists():
            shutil.rmtree(clip_dir)
        clip_dir.mkdir(parents=True)
        mp4 = clip_dir / "source.mp4"
        print(f"[qc] {i}/{len(clips)} dl {cid} ({c['nhl_type']} P{c['period']} {c['time']})", flush=True)
        if not download(cid, pk, mp4):
            reports.append({**c, "status": "dl_fail", "n_events": 0})
            continue

        cap = cv2.VideoCapture(str(mp4))
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 60.0)
        nframes = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        cap.release()
        end = min(nframes - 1, int(fps * MAX_CLIP_SEC)) if MAX_CLIP_SEC > 0 else max(0, nframes - 1)
        cache = clip_dir / "cache"
        out_mp4 = clip_dir / "overlay.mp4"
        cmd = [
            sys.executable,
            str(PKG / "hockey_research" / "render_nhl_broadcast.py"),
            "--video", str(mp4),
            "--start", "0",
            "--end", str(end),
            "--stride", str(STRIDE),
            "--batch-size", bs,
            "--home", home,
            "--away", away,
            "--cache-dir", str(cache),
            "--out", str(out_mp4),
            "--out-width", str(OUT_W),
            "--fast",
            # QC exists to measure quality: keep the puck net at full res so
            # crease/goal-mouth tracks aren't lost to the fast-mode 640 cap.
            "--puck-imgsz", "960",
            "--player-every", str(PLAYER_EVERY),
            "--puck-crop", str(PUCK_CROP),
        ]
        if SKIP_RENDER:
            cmd.append("--skip-render")
        env = dict(os.environ)
        env["HOCKEY_WEIGHTS_DIR"] = str(ROOT)
        env["PYTHONUNBUFFERED"] = "1"
        log_path = clip_dir / "render.log"
        t0 = time.time()
        rc, timed_out = run_render(cmd, env, log_path, TIMEOUT_S)
        elapsed = round(time.time() - t0, 1)

        cdir = find_cache(clip_dir, cache)
        if cdir is None:
            print(f"[qc] FAIL {cid} ec={rc} timeout={timed_out} no_cache", flush=True)
            # keep last lines of log as render_err
            try:
                tail = log_path.read_text().splitlines()[-20:]
                (clip_dir / "render_err.txt").write_text("\n".join(tail))
            except Exception:
                pass
            reports.append({**c, "status": "timeout" if timed_out else "render_fail", "elapsed_s": elapsed, "n_events": 0})
            continue

        try:
            ev, analytics, flags, extra = build_events_from_cache(cdir, clip_dir, home, away, end)
        except Exception as e:
            print(f"[qc] FAIL {cid} events_err={type(e).__name__}: {e}", flush=True)
            reports.append({**c, "status": "events_fail", "elapsed_s": elapsed, "n_events": 0, "err": str(e)[:200]})
            continue

        lines = playlog_lines(ev)
        (clip_dir / "playlog.json").write_text(json.dumps(lines, indent=2, default=str))

        has_goal = any(str(r.get("event", "")) == "GOAL" for _, r in ev.iterrows()) if len(ev) else False
        goal_teams = [
            str(r.get("team", ""))
            for _, r in ev.iterrows()
            if str(r.get("event", "")) == "GOAL"
        ] if len(ev) else []
        nhl_side = c.get("nhl_side")
        nhl_goal_miss = str(c.get("nhl_type", "")).lower() == "goal" and not has_goal
        team_mismatch = (
            str(c.get("nhl_type", "")).lower() == "goal"
            and nhl_side in ("HOME", "AWAY")
            and has_goal
            and nhl_side not in goal_teams
        )
        hard_flags = [f for f in flags if f.get("severity") == "hard"]

        overlay_ok = (not SKIP_RENDER) and rc == 0 and out_mp4.exists()
        if nhl_goal_miss:
            status = "goal_miss"
            print(f"[qc] FAIL {cid} nhl=goal but no GOAL event in play-log", flush=True)
        elif team_mismatch:
            status = "team_mismatch"
            print(f"[qc] FAIL {cid} GOAL team={goal_teams} NHL side={nhl_side}", flush=True)
        elif hard_flags:
            status = "qc_hard_fail"
            print(f"[qc] FAIL {cid} hard flags={[f.get('check') for f in hard_flags]}", flush=True)
        elif SKIP_RENDER and rc == 0:
            status = "ok"
        elif overlay_ok:
            status = "ok"
        elif cdir is not None and rc != 0:
            status = "ok_salvaged"
            print(f"[qc] WARN {cid} salvaged after ec={rc} timeout={timed_out}", flush=True)
        else:
            status = "ok_no_overlay"

        if out_mp4.exists():
            cap = cv2.VideoCapture(str(out_mp4))
            ofps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
            for tag, tsec in [("mid", end / fps * 0.55), ("end", max(0.0, end / fps - 0.3))]:
                cap.set(cv2.CAP_PROP_POS_FRAMES, int(tsec * ofps))
                ok_f, frame = cap.read()
                if ok_f:
                    cv2.imwrite(str(clip_dir / f"still_{tag}.jpg"), frame)
            cap.release()

        # Fallback telemetry: which rescue paths fired and how much they covered.
        # This is the "situations a/b/c" map for shrinking fallback dependence.
        fb_path = cdir / "fallbacks.json" if cdir is not None else None
        fallbacks = []
        if fb_path is not None and fb_path.exists():
            try:
                fallbacks = json.loads(fb_path.read_text())
                shutil.copy2(fb_path, clip_dir / "fallbacks.json")
            except Exception:
                fallbacks = []
        fb_kinds = {}
        for rec in fallbacks:
            k = str(rec.get("kind", "?"))
            fb_kinds[k] = fb_kinds.get(k, 0) + 1

        print(f"[qc] {status.upper()} {cid} events={len(ev)} goal={int(has_goal)} {elapsed}s nhl={c['nhl_type']}", flush=True)
        for ln in lines:
            print(f"    {ln['t']:6.2f}s  {ln['playlog']}", flush=True)
        if fb_kinds:
            print(f"    fallbacks: {fb_kinds}", flush=True)
        reports.append({
            **c,
            "status": status,
            "elapsed_s": elapsed,
            "n_events": int(len(ev)),
            "has_goal": has_goal,
            "goal_teams": goal_teams,
            "nhl_side": nhl_side,
            "qc_flags": flags,
            "fallback_kinds": fb_kinds,
            "adjudication": extra.get("adjudication"),
            "scorebug": extra.get("scorebug"),
            "stoppage_events": extra.get("stoppage_events"),
            "playlog": lines,
            "overlay": str(out_mp4) if out_mp4.exists() else None,
            "analytics_teams": {
                tm: {k: analytics.get("teams", {}).get(tm, {}).get(k)
                     for k in ("goals", "shots", "sog", "fenwick", "zone_entries_carry", "zone_exits_carry", "xG")}
                for tm in ("HOME", "AWAY")
            } if analytics else {},
        })

    (QC / "qc_report.json").write_text(json.dumps(reports, indent=2, default=str))
    ok = [r for r in reports if str(r.get("status", "")).startswith("ok")]
    bad = [r for r in reports if not str(r.get("status", "")).startswith("ok")]
    print(f"[qc] DONE ok={len(ok)}/{len(reports)} bad={[r.get('clip_id') for r in bad]} → {QC / 'qc_report.json'}", flush=True)
    if bad or len(ok) < len(reports) or len(reports) < n_expected:
        raise SystemExit(
            f"QC incomplete: ok={len(ok)}/{max(len(reports), n_expected)} "
            f"bad={[(r.get('clip_id'), r.get('status')) for r in bad]}"
        )


if __name__ == "__main__":
    main()
