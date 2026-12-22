#!/usr/bin/env python3
"""Run git detect_events + systems on this week's NHL goal sprites.

Week = 2026-12-08 .. 2026-12-15. Sprites are 10 Hz PPT tracks (inches → rink feet).
Writes cpb_gap_audit/week_sprites/{events,systems,gaps}.csv and appends
hockey-data-hub fct_goal_sprites parquet for season 20262027.
"""
from __future__ import annotations

import json
import sys
import time
import urllib.request
from collections import Counter
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
HUB = Path("/Users/emilyfehr8/CascadeProjects/hockey-data-hub")
sys.path.insert(0, str(ROOT / "hockey_research"))
sys.path.insert(0, str(HUB / "pipelines"))

import puck_belief as PB
from events import detect_events
from extract_goal_sprites import BROWSER_HEADERS, GoalSpriteExtractor
from systems import classify_frame_system

WEEK_START = date(2026, 12, 8)
WEEK_END = date(2026, 12, 15)
OUT = ROOT / "cpb_gap_audit" / "week_sprites"
PARQUET = HUB / "data" / "parquet" / "fct_goal_sprites" / "season=20262027" / "part-0.parquet"
H = {"User-Agent": "Mozilla/5.0", "Referer": "https://www.nhl.com/", "Origin": "https://www.nhl.com"}


def _get(url: str):
    req = urllib.request.Request(url, headers=H)
    with urllib.request.urlopen(req, timeout=20) as r:
        return json.loads(r.read())


def week_games() -> list[dict]:
    seen: dict[int, dict] = {}
    d = WEEK_START
    while d <= WEEK_END:
        data = _get(f"https://api-web.nhle.com/v1/schedule/{d.isoformat()}")
        for week in data.get("gameWeek", []):
            wd = week.get("date")
            if not wd or not (WEEK_START.isoformat() <= wd <= WEEK_END.isoformat()):
                continue
            for g in week.get("games", []):
                gid = int(g["id"])
                seen[gid] = {
                    "game_id": gid,
                    "date": wd,
                    "state": g.get("gameState"),
                    "matchup": f"{g.get('awayTeam', {}).get('abbrev', '?')}@{g.get('homeTeam', {}).get('abbrev', '?')}",
                }
        d += timedelta(days=1)
    final = [seen[k] for k in sorted(seen) if seen[k]["state"] in ("FINAL", "OFF")]
    pending = [seen[k] for k in sorted(seen) if seen[k]["state"] not in ("FINAL", "OFF")]
    print(f"week games={len(seen)} final={len(final)} not_final={len(pending)}", flush=True)
    for row in pending:
        print(f"  skip {row['game_id']} {row['date']} {row['state']} {row['matchup']}", flush=True)
    return final


def inches_to_ft(x, y) -> tuple[float, float]:
    return float(x) / 12.0 - 100.0, float(y) / 12.0 - 42.5


def parse_sprite(raw_frames, home_id: int, goalie_ids: set[int]) -> tuple[pd.DataFrame, pd.DataFrame]:
    puck_rows, pl_rows = [], []
    for fi, fr in enumerate(raw_frames or []):
        on = fr.get("onIce") or {}
        if len(on) > 13 or len(on) < 2:
            continue
        t = round(fi * 0.1, 3)
        for ek, ent in on.items():
            try:
                x, y = inches_to_ft(ent["x"], ent["y"])
            except (TypeError, ValueError, KeyError):
                continue
            pid = ent.get("playerId")
            if str(ek) == "1" or not pid:
                puck_rows.append({"frame": fi, "t": t, "x_ft": x, "y_ft": y, "score": 0.95})
                continue
            ipid = int(pid)
            pl_rows.append({
                "frame": fi,
                "t": t,
                "track_id": ipid,
                "player_id": str(ipid),
                "team": "HOME" if ent.get("teamId") == home_id else "AWAY",
                "role_cid": 3 if ipid in goalie_ids else 4,
                "foot_x_ft": x,
                "foot_y_ft": y,
            })
    return pd.DataFrame(puck_rows), pd.DataFrame(pl_rows)


def attack_override(pk: pd.DataFrame, scoring_home: bool) -> dict[str, float] | None:
    if pk is None or len(pk) < 4:
        return None
    end = pk.sort_values("frame").tail(8)
    end_x = float(np.median(end["x_ft"]))
    gx = -89.0 if end_x < 0 else 89.0
    att = "HOME" if scoring_home else "AWAY"
    other = "AWAY" if att == "HOME" else "HOME"
    return {att: gx, other: -gx}


def summarize_system(frame_rows: list[dict]) -> dict | None:
    usable = [r for r in frame_rows if r.get("def_system") not in (None, "", "INSUFFICIENT")]
    if not usable:
        return None
    n = len(usable)
    tail = usable[int(n * 0.55):] or usable
    end = [r for r in tail if str(r.get("zone", "")).startswith("END")]
    use = end or tail

    def mode(key: str):
        vals = [r.get(key) for r in use if r.get(key) not in (None, "")]
        return Counter(vals).most_common(1)[0][0] if vals else None

    def_sys = mode("def_system")
    match = [r for r in use if r.get("def_system") == def_sys] or use

    def med_num(key: str, nd: int = 2):
        xs = [float(r[key]) for r in match if r.get(key) is not None]
        return round(float(np.median(xs)), nd) if xs else None

    return {
        "zone": mode("zone"),
        "strength": mode("strength"),
        "def_team": mode("def_team"),
        "def_system": def_sys,
        "off_system": mode("off_system"),
        "rush": mode("rush"),
        "layers": mode("layers"),
        "mean_man_dist_ft": med_num("mean_man_dist_ft"),
        "def_in_house": med_num("def_in_house", 0),
        "strong_side_att": med_num("strong_side_att", 0),
        "n_home": med_num("n_home", 0),
        "n_away": med_num("n_away", 0),
    }


def sprite_records(game_id, event_id, season_id, period, scoring_team_id, raw_frames, player_map) -> list[dict]:
    rows = []
    for f_idx, frame in enumerate(raw_frames or []):
        on_ice = frame.get("onIce") or {}
        for entity_key, entity in on_ice.items():
            raw_pid = entity.get("playerId")
            pid = int(raw_pid) if raw_pid and str(raw_pid).isdigit() else None
            sweater = entity.get("sweaterNumber")
            sweater_num = int(sweater) if sweater and str(sweater).isdigit() else None
            ent_type = "puck" if str(entity_key) == "1" or not pid else "skater"
            rows.append({
                "game_id": game_id,
                "event_id": event_id,
                "season_id": season_id,
                "period": period,
                "frame_index": f_idx,
                "timestamp": frame.get("timeStamp"),
                "entity_type": ent_type,
                "player_id": pid,
                "player_uuid": player_map.get(pid) if pid else None,
                "sweater_number": sweater_num,
                "team_tricode": entity.get("teamAbbrev"),
                "is_scoring_team": entity.get("teamId") == scoring_team_id,
                "coord_x": entity.get("x"),
                "coord_y": entity.get("y"),
            })
    return rows


def append_parquet(records: list[dict]) -> None:
    if not records:
        return
    new_df = pd.DataFrame(records)
    if PARQUET.exists():
        old = pd.read_parquet(PARQUET)
        df = pd.concat([old, new_df], ignore_index=True)
        df.drop_duplicates(
            subset=["game_id", "event_id", "frame_index", "entity_type", "player_id"],
            keep="last",
            inplace=True,
        )
    else:
        df = new_df
    df.sort_values(by=["game_id", "event_id", "frame_index", "entity_type"], inplace=True)
    PARQUET.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(PARQUET, index=False)
    print(f"parquet rows={len(df)} → {PARQUET}", flush=True)


def main() -> None:
    only = None
    if len(sys.argv) > 1:
        only = int(sys.argv[1])
    games = week_games()
    if only:
        games = [g for g in games if g["game_id"] == only]
        print(f"limited to {only} n={len(games)}", flush=True)

    OUT.mkdir(parents=True, exist_ok=True)
    ev_path, sy_path = OUT / "events.csv", OUT / "systems.csv"
    done = set()
    if ev_path.exists() and not only:
        prev = pd.read_csv(ev_path)
        if len(prev):
            done = set(zip(prev.game_id.astype(int), prev.event_id.astype(int)))
    # goals with zero events still count as done via systems
    if sy_path.exists() and not only:
        prev_s = pd.read_csv(sy_path)
        if len(prev_s):
            done |= set(zip(prev_s.game_id.astype(int), prev_s.event_id.astype(int)))

    extractor = GoalSpriteExtractor()
    event_parts: list[pd.DataFrame] = []
    system_rows: list[dict] = []
    gap_parts: list[pd.DataFrame] = []
    parquet_rows: list[dict] = []
    n_sprites = 0
    n_fail = 0

    for i, ginfo in enumerate(games, 1):
        gid = ginfo["game_id"]
        try:
            pbp = _get(f"https://api-web.nhle.com/v1/gamecenter/{gid}/play-by-play")
        except Exception as e:
            print(f"  PBP fail {gid}: {e}", flush=True)
            n_fail += 1
            continue
        home_id = int(pbp["homeTeam"]["id"])
        season_id = int(pbp.get("season") or 20262027)
        goalie_ids = {
            int(r["playerId"])
            for r in pbp.get("rosterSpots", [])
            if r.get("positionCode") == "G" and r.get("playerId")
        }
        goals = [p for p in pbp.get("plays", []) if p.get("typeDescKey") == "goal" and p.get("pptReplayUrl")]
        print(f"[{i}/{len(games)}] {gid} {ginfo['date']} {ginfo['matchup']} goals={len(goals)}", flush=True)
        for goal in goals:
            eid = int(goal.get("eventId"))
            if (gid, eid) in done:
                continue
            try:
                raw = _get(goal["pptReplayUrl"])
            except Exception as e:
                print(f"    sprite fail {gid}/{eid}: {e}", flush=True)
                n_fail += 1
                continue
            if not isinstance(raw, list) or len(raw) < 8:
                continue
            details = goal.get("details") or {}
            scoring_team_id = details.get("eventOwnerTeamId")
            period = (goal.get("periodDescriptor") or {}).get("number", 1)
            pk, pl = parse_sprite(raw, home_id, goalie_ids)
            if len(pl) < 20 or len(pk) < 4:
                continue
            n_sprites += 1
            agx = attack_override(pk, scoring_team_id == home_id)
            try:
                ev = detect_events(pl, pk, attack_gx_override=agx)
            except Exception as e:
                print(f"    events fail {gid}/{eid}: {e}", flush=True)
                n_fail += 1
                ev = pd.DataFrame()
            if len(ev):
                ev = ev.copy()
                ev["game_id"] = gid
                ev["event_id"] = eid
                event_parts.append(ev)
            else:
                # mark analyzed even with zero events
                event_parts.append(pd.DataFrame([{
                    "frame": -1, "t": 0.0, "event": "_NONE", "subtype": "",
                    "team": "", "track_id": -1, "x_ft": 0.0, "y_ft": 0.0,
                    "meta": "", "game_id": gid, "event_id": eid,
                }]))

            sys_frames = []
            pk_by = {int(r.frame): (float(r.x_ft), float(r.y_ft)) for r in pk.itertuples()}
            for f, g in pl.groupby("frame"):
                sys_frames.append(classify_frame_system(g, pk_by.get(int(f))))
            summary = summarize_system(sys_frames)
            if summary:
                system_rows.append({"game_id": gid, "event_id": eid, **summary})

            try:
                gaps = PB.evaluate_gap_forecasts(
                    pk, players_df=pl, sticks_by_frame={}, H_i2f_map={},
                    fps=10.0, min_gap_s=0.12, min_obs_score=0.70,
                    attack_gx=agx,
                )
                if gaps is not None and len(gaps):
                    gaps = gaps.copy()
                    gaps["game_id"] = gid
                    gaps["event_id"] = eid
                    gap_parts.append(gaps)
            except Exception as e:
                print(f"    cpb fail {gid}/{eid}: {e}", flush=True)

            parquet_rows.extend(sprite_records(
                gid, eid, season_id, period, scoring_team_id, raw, extractor.player_map,
            ))
            time.sleep(0.05)

        if i % 10 == 0 or i == len(games):
            _flush(event_parts, system_rows, gap_parts, ev_path, sy_path)
            event_parts.clear()
            system_rows.clear()
            gap_parts.clear()
            if parquet_rows and not only:
                append_parquet(parquet_rows)
                parquet_rows.clear()

    if only and parquet_rows:
        append_parquet(parquet_rows)
    _write_summary(ev_path, sy_path, OUT / "gaps.csv", n_sprites, n_fail, len(games))


def _flush(event_parts, system_rows, gap_parts, ev_path, sy_path) -> None:
    if event_parts:
        chunk = pd.concat(event_parts, ignore_index=True)
        if ev_path.exists():
            chunk = pd.concat([pd.read_csv(ev_path), chunk], ignore_index=True)
        chunk.drop_duplicates(subset=["game_id", "event_id", "frame", "event", "track_id", "t"], keep="last", inplace=True)
        chunk.to_csv(ev_path, index=False)
    if system_rows:
        sdf = pd.DataFrame(system_rows)
        if sy_path.exists():
            sdf = pd.concat([pd.read_csv(sy_path), sdf], ignore_index=True)
        sdf.drop_duplicates(subset=["game_id", "event_id"], keep="last", inplace=True)
        sdf.to_csv(sy_path, index=False)
    if gap_parts:
        gdf = pd.concat(gap_parts, ignore_index=True)
        gp = OUT / "gaps.csv"
        if gp.exists():
            gdf = pd.concat([pd.read_csv(gp), gdf], ignore_index=True)
        gdf.to_csv(gp, index=False)


def _write_summary(ev_path, sy_path, gap_path, n_sprites, n_fail, n_games) -> None:
    summary: dict = {
        "week": f"{WEEK_START.isoformat()}..{WEEK_END.isoformat()}",
        "games": n_games,
        "sprites_this_run": n_sprites,
        "failures": n_fail,
    }
    if ev_path.exists():
        ev = pd.read_csv(ev_path)
        real = ev[ev["event"] != "_NONE"] if "event" in ev.columns else ev
        summary["goals_analyzed"] = int(ev.groupby(["game_id", "event_id"]).ngroups) if len(ev) else 0
        summary["events_detected"] = int(len(real))
        summary["event_counts"] = real["event"].value_counts().to_dict() if len(real) else {}
    if sy_path.exists():
        sy = pd.read_csv(sy_path)
        summary["systems"] = int(len(sy))
        if len(sy):
            summary["def_system_counts"] = sy["def_system"].value_counts().to_dict()
            summary["off_system_counts"] = sy["off_system"].value_counts().to_dict()
            summary["rush_counts"] = sy["rush"].value_counts().to_dict()
    if gap_path.exists():
        gaps = pd.read_csv(gap_path)
        if len(gaps):
            summary["cpb"] = PB.summarize_gap_forecasts(gaps)
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2, default=str))
    print(json.dumps({k: summary[k] for k in summary if k not in ("event_counts", "def_system_counts", "off_system_counts")}, indent=2, default=str), flush=True)
    if "event_counts" in summary:
        print("events", summary["event_counts"], flush=True)


if __name__ == "__main__":
    main()
