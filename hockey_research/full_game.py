#!/usr/bin/env python3
"""Full-game run: NHL condensed game (all live play, stoppages removed) split across N runners.

shard    : download the game's condensed video, render chunk CHUNK_IDX ([i*L, (i+1)*L) + overlap) → chunk_<i>.json
scorebug : read the scorebug over the whole video once → scorebug.json (grading answer key)
summary  : merge chunks (each event owned by the chunk whose core range holds its frame), grade vs NHL
           play-by-play; the scorebug is only an answer key (goal times, visible shots), never an input.
"""
from __future__ import annotations

import json
import math
import os
import sys
import time
from pathlib import Path

import cv2
import pandas as pd

ROOT = Path(os.environ.get("HOCKEY_ROOT", Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(ROOT / "hockey_research"))
import qc_few_clips as Q  # noqa: E402
import events as EV  # noqa: E402

OUT = Path(os.environ.get("FG_OUT", ROOT / "full_game"))
OUT.mkdir(parents=True, exist_ok=True)
GAME_ID = int(os.environ.get("FG_GAME_ID", "2025020013"))
N_CHUNKS = max(1, int(os.environ.get("FG_CHUNKS", "20")))
OVERLAP_S = float(os.environ.get("FG_OVERLAP_SEC", "3"))
STRIDE = int(os.environ.get("QC_STRIDE", "2"))
TIMEOUT_S = float(os.environ.get("CLIP_TIMEOUT_SEC", "3000"))


def game_meta() -> dict:
    rr = Q.get_json(f"https://api-web.nhle.com/v1/gamecenter/{GAME_ID}/right-rail")
    pbp = Q.get_json(f"https://api-web.nhle.com/v1/gamecenter/{GAME_ID}/play-by-play")
    vid = (rr.get("gameVideo") or {}).get("condensedGame")
    if not vid:
        raise SystemExit(f"no condensed game video for {GAME_ID}")
    return {
        "video_id": int(vid),
        "home": pbp["homeTeam"]["abbrev"], "away": pbp["awayTeam"]["abbrev"],
        "home_id": pbp["homeTeam"]["id"], "away_id": pbp["awayTeam"]["id"],
        "plays": pbp.get("plays", []),
    }


def shard(idx: int) -> None:
    m = game_meta()
    mp4 = OUT / "game.mp4"
    t0 = time.time()
    if not Q.download(m["video_id"], Q.policy_key(), mp4):
        raise SystemExit("download failed")
    cap = cv2.VideoCapture(str(mp4))
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    nf = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    cap.release()
    core = math.ceil(nf / N_CHUNKS)
    c0, c1 = idx * core, min(nf, (idx + 1) * core)
    s, e = max(0, c0 - int(OVERLAP_S * fps)), min(nf - 1, c1 + int(OVERLAP_S * fps))
    cache = OUT / f"cache_{idx}"
    cmd = [
        sys.executable, str(ROOT / "hockey_research" / "render_nhl_broadcast.py"),
        "--video", str(mp4), "--start", str(s), "--end", str(e), "--stride", str(STRIDE),
        "--batch-size", "2", "--home", m["home"], "--away", m["away"],
        "--cache-dir", str(cache), "--out", str(OUT / f"overlay_{idx}.mp4"), "--out-width", "960",
        "--fast", "--puck-imgsz", "960", "--skip-render", "--scorebug", "0",
    ]
    env = dict(os.environ, HOCKEY_WEIGHTS_DIR=str(ROOT), PYTHONUNBUFFERED="1")
    print(f"[fg] game={GAME_ID} {m['away']}@{m['home']} chunk {idx}/{N_CHUNKS} frames {s}-{e} core {c0}-{c1} fps={fps:.2f}", flush=True)
    rc, timed_out = Q.run_render(cmd, env, OUT / f"render_{idx}.log", TIMEOUT_S)
    cdir = Q.find_cache(OUT, cache) or cache
    ev = pd.DataFrame()
    try:
        if (cdir / "events.csv").exists():
            ev = pd.read_csv(cdir / "events.csv")
        elif (cdir / "pucks.csv").exists() and (cdir / "players_tracked.csv").exists():
            ev = EV.detect_events(pd.read_csv(cdir / "players_tracked.csv"), pd.read_csv(cdir / "pucks.csv"))
    except pd.errors.EmptyDataError:
        ev = pd.DataFrame()
    if len(ev) and "frame" in ev.columns:
        ev = ev[(ev["frame"] >= c0) & (ev["frame"] < c1)]
    meta_p = cdir / "meta.json"
    calib = calib_stats(json.loads(meta_p.read_text()), c0, c1) if meta_p.exists() else None
    n_pk = 0
    try:
        n_pk = len(pd.read_csv(cdir / "pucks.csv")) if (cdir / "pucks.csv").exists() else 0
    except pd.errors.EmptyDataError:
        pass
    rec = {
        "chunk": idx, "game_id": GAME_ID, "rc": rc, "timed_out": timed_out, "elapsed_s": round(time.time() - t0, 1),
        "fps": fps, "frames": [s, e], "core": [c0, c1], "video_s": round(nf / fps, 1),
        "calib": calib, "puck_rows": n_pk,
        "events": json.loads(ev.to_json(orient="records")) if len(ev) else [],
    }
    (OUT / f"chunk_{idx}.json").write_text(json.dumps(rec, default=str))
    print(f"[fg] chunk {idx} rc={rc} timeout={timed_out} events={len(rec['events'])} elapsed={rec['elapsed_s']}s", flush=True)


def scorebug() -> None:
    import scorebug as SB

    m = game_meta()
    mp4 = OUT / "game.mp4"
    if not Q.download(m["video_id"], Q.policy_key(), mp4):
        raise SystemExit("download failed")
    cap = cv2.VideoCapture(str(mp4))
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    nf = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    cap.release()
    t0 = time.time()
    rows = SB.read_series(str(mp4), 0, nf, m["home"], m["away"])
    ch = SB.score_changes(rows)
    (OUT / "scorebug.json").write_text(json.dumps({"fps": fps, "rows": rows, "changes": ch}))
    print(f"[fg] scorebug reads={len(rows)} changes={[(round(c['t_change'], 1), c['team'], c['score']) for c in ch]} "
          f"in {time.time() - t0:.0f}s", flush=True)


def nhl_shots_in_video(m: dict, rows: list[dict], side: dict) -> list[tuple[float, str]]:
    """NHL SOG/goals that the condensed video actually shows: match period + clock to scorebug reads."""
    seg, per, last = [], 1, None
    for r in rows:
        c = r.get("clock")
        if c is not None:
            if last is not None and c > last + 300:
                per += 1
            last = c
        seg.append(per)
    out = []
    for p in m["plays"]:
        if p.get("typeDescKey") not in ("shot-on-goal", "goal"):
            continue
        tm = side.get((p.get("details") or {}).get("eventOwnerTeamId"))
        pn = (p.get("periodDescriptor") or {}).get("number")
        if not tm or not pn or pn > 3:
            continue
        mm, ss = map(int, str(p.get("timeInPeriod", "0:0")).split(":"))
        rem = 1200 - (mm * 60 + ss)
        cand = [(abs(r["clock"] - rem), r["t"]) for r, sg in zip(rows, seg)
                if sg == pn and r.get("clock") is not None and abs(r["clock"] - rem) <= 1.0]
        if cand:
            out.append((min(cand)[1], tm))
    return out


CALIB_MIN_PCT = float(os.environ.get("FG_CALIB_MIN_PCT", "50"))


def calib_stats(meta: dict, c0: int, c1: int) -> dict:
    """Calibrated-frame share over a chunk's core frames, from render meta.json h_method provenance.
    Uncalibrated frames have no rink coordinates, so their puck detections are dropped."""
    hm = {int(k): v for k, v in (meta.get("h_method") or {}).items() if c0 <= int(k) < c1}
    n = len(hm)
    cal = sum(1 for v in hm.values() if v != "none")
    methods: dict = {}
    for v in hm.values():
        methods[v] = methods.get(v, 0) + 1
    return {"frames": n, "calibrated": cal, "pct": round(100.0 * cal / n, 1) if n else 0.0, "methods": methods}


def calib_section(chunks: list[dict], n_chunks: int, min_pct: float = CALIB_MIN_PCT) -> tuple[list[str], list[int]]:
    """Per-chunk calibration table; flags chunks below min_pct or missing (failed runner)."""
    by = {c["chunk"]: c for c in chunks}
    low: list[int] = []
    tot_f = tot_c = 0
    rows = ["| chunk | calibrated % | frames | puck rows | methods |", "|---|---|---|---|---|"]
    for i in range(n_chunks):
        c = by.get(i)
        cb = (c or {}).get("calib")
        if not cb:
            low.append(i)
            rows.append(f"| {i} | **missing** | | | |")
            continue
        tot_f += cb["frames"]
        tot_c += cb["calibrated"]
        flag = cb["pct"] < min_pct
        if flag:
            low.append(i)
        pct = f"**{cb['pct']:.0f}**" if flag else f"{cb['pct']:.0f}"
        rows.append(f"| {i} | {pct} | {cb['frames']} | {c.get('puck_rows', '')} | {cb['methods']} |")
    overall = 100.0 * tot_c / tot_f if tot_f else 0.0
    head = [f"rink calibration: {overall:.0f}% of frames · chunks below {min_pct:.0f}% or missing: {low or 'none'}"]
    return head + ["", "<details><summary>per-chunk calibration</summary>", ""] + rows + ["", "</details>"], low


def dedupe_goals(ev: pd.DataFrame, window_s: float = 8.0) -> pd.DataFrame:
    """One goal per team per stoppage: a same-team GOAL within window_s of the previous one is the same goal
    seen from both sides of a chunk boundary (condensed NYI@PIT: chunk 1 t=27.8, chunk 2 t=30.4)."""
    if not len(ev) or "event" not in ev.columns:
        return ev
    ev = ev.sort_values("t").reset_index(drop=True)
    last: dict = {}
    drop = []
    for i, r in ev[ev["event"] == "GOAL"].iterrows():
        tm = r.get("team")
        if tm in last and float(r["t"]) - last[tm] <= window_s:
            drop.append(i)
        else:
            last[tm] = float(r["t"])
    return ev.drop(index=drop).reset_index(drop=True)


def summary() -> None:
    m = game_meta()
    side = {m["home_id"]: "HOME", m["away_id"]: "AWAY"}
    nhl = {"HOME": {"goals": 0, "sog": 0}, "AWAY": {"goals": 0, "sog": 0}}
    for p in m["plays"]:
        typ = p.get("typeDescKey")
        tm = side.get((p.get("details") or {}).get("eventOwnerTeamId"))
        if tm and typ in ("goal", "shot-on-goal"):
            nhl[tm]["sog"] += 1
            if typ == "goal":
                nhl[tm]["goals"] += 1
    chunks = [json.loads(f.read_text()) for f in sorted(OUT.glob("chunk_*.json"))]
    ev = dedupe_goals(pd.DataFrame([e for c in chunks for e in c["events"]]))
    det = {"HOME": {"goals": 0, "sog": 0}, "AWAY": {"goals": 0, "sog": 0}}
    goals = []
    sb_line = "scorebug: not available"
    sb_path = OUT / "scorebug.json"
    if sb_path.exists():
        import scorebug as SB

        sb = json.loads(sb_path.read_text())
        truth = [(round(SB.goal_time(sb["rows"], c)[0], 1), c["team"]) for c in sb["changes"]]
        dg = [(float(r.t), str(r.team)) for r in ev.itertuples() if r.event == "GOAL"] if len(ev) else []
        tp = sum(1 for t, tm in truth if any(tm == d_tm and abs(t - d_t) <= 6.0 for d_t, d_tm in dg))
        sb_line = (f"goal truth (scorebug answer key, not used for detection): {truth} · "
                   f"detected-goal recall {tp}/{len(truth)} · false goals {max(0, len(dg) - tp)}")
    if len(ev):
        ev = ev.sort_values("frame")
        for r in ev.itertuples():
            tm = str(getattr(r, "team", ""))
            if tm not in det:
                continue
            if r.event == "GOAL":
                det[tm]["goals"] += 1
                goals.append((round(float(r.t), 1), tm))
            if r.event == "SHOT_ATTEMPT" and "outcome=SOG" in str(getattr(r, "meta", "")):
                det[tm]["sog"] += 1
    vis_line = ""
    if sb_path.exists():
        vis = nhl_shots_in_video(m, sb["rows"], side)
        hit = {"HOME": 0, "AWAY": 0}
        tot = {"HOME": 0, "AWAY": 0}
        shot_ev = ev[ev["event"].isin(["SHOT_ATTEMPT", "GOAL", "ONE_TIMER", "REBOUND_SHOT"])] if len(ev) else ev
        for t, tm in vis:
            tot[tm] += 1
            if len(shot_ev) and ((shot_ev["team"] == tm) & ((shot_ev["t"] - t).abs() <= 3.0)).any():
                hit[tm] += 1
        vis_line = (f"NHL SOG visible in the video (play-by-play mapped via scorebug clock): "
                    f"{m['home']} {tot['HOME']} ({hit['HOME']} detected ±3s) · {m['away']} {tot['AWAY']} "
                    f"({hit['AWAY']} detected ±3s) — the condensed game omits the rest")
        nhl["HOME"]["sog_visible"], nhl["AWAY"]["sog_visible"] = tot["HOME"], tot["AWAY"]
        det["HOME"]["sog_visible_hit"], det["AWAY"]["sog_visible_hit"] = hit["HOME"], hit["AWAY"]
    el = [c["elapsed_s"] for c in chunks]
    video_s = chunks[0]["video_s"] if chunks else 0
    md = [f"## Full game {GAME_ID}: {m['away']} @ {m['home']} (condensed game, {video_s/60:.1f} min of live play)", "",
          f"chunks done: {len(chunks)}/{N_CHUNKS} · timeouts: {sum(c['timed_out'] for c in chunks)} · "
          f"slowest chunk: {max(el) if el else 0:.0f}s · median: {sorted(el)[len(el)//2] if el else 0:.0f}s", "",
          "| | NHL goals | detected goals | NHL SOG | detected SOG |", "|---|---|---|---|---|"]
    for tm, ab in (("HOME", m["home"]), ("AWAY", m["away"])):
        md.append(f"| {tm} {ab} | {nhl[tm]['goals']} | {det[tm]['goals']} | {nhl[tm]['sog']} | {det[tm]['sog']} |")
    cal_lines, cal_low = calib_section(chunks, N_CHUNKS)
    md += ["", sb_line, "", vis_line, "", f"detected goals (video t, team): {goals}", "",
           f"events total: {len(ev)} · by type: {ev['event'].value_counts().to_dict() if len(ev) else {}}", ""] + cal_lines
    text = "\n".join(md)
    print(text)
    (OUT / "full_game_report.json").write_text(json.dumps(
        {"game_id": GAME_ID, "nhl": nhl, "detected": det, "goals": goals, "chunk_elapsed_s": el, "n_events": len(ev),
         "calib": {c["chunk"]: c.get("calib") for c in chunks}, "calib_low_chunks": cal_low}, indent=2))
    if os.environ.get("GITHUB_STEP_SUMMARY"):
        with open(os.environ["GITHUB_STEP_SUMMARY"], "a") as fh:
            fh.write(text + "\n")
    if len(ev):
        ev.to_csv(OUT / "full_game_events.csv", index=False)


if __name__ == "__main__":
    if sys.argv[1:] == ["summary"]:
        summary()
    elif sys.argv[1:] == ["scorebug"]:
        scorebug()
    else:
        shard(int(os.environ.get("FG_CHUNK_IDX", "0")))
