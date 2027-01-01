#!/usr/bin/env python3
"""Score detected events against NHL play-by-play.

Ground truth is used only here, after detection. It is never passed into the detector.

Video time is not game time. A play-by-play event is visible only when the scorebug
clock and period in the video match that event. A single-goal clip can also name the
truth event by NHL eventId.

Team ownership, checked on game 2025020011 before this scorer was written:
  goal, shot-on-goal, missed-shot, blocked-shot, giveaway, takeaway, faceoff
  all use details.eventOwnerTeamId.
  On blocked shots that id is the shooting team (32/32), not the blocking team.
  Our BLOCKED_SHOT.team is the blocking team, so the scorer compares the shooter.
  On faceoffs the owner is the winning team (55/55).
  Our TURNOVER.team is the team that gained the puck. NHL takeaway owner is that
  same team. NHL giveaway owner is the team that lost the puck, so a GIVEAWAY
  prediction is compared with the opposite team.

Matching is one-to-one, same mapped type, same team, within +/- 3 seconds.
A prediction with no team cannot match a team-owned truth event.
"""
from __future__ import annotations

import argparse
import json
import math
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

MATCH_S = 3.0
CLOCK_TOL_S = 1.0
SPRITE_HEADERS = {
    "User-Agent": "Mozilla/5.0",
    "Referer": "https://www.nhl.com/",
    "Origin": "https://www.nhl.com",
}
API_HEADERS = {"User-Agent": "Mozilla/5.0"}

# NHL type -> the team named by eventOwnerTeamId.
TRUTH_TYPES = (
    "goal",
    "shot-on-goal",
    "missed-shot",
    "blocked-shot",
    "faceoff",
    "giveaway",
    "takeaway",
)


def _get_json(url: str, headers: dict) -> dict | list:
    req = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(req, timeout=30) as r:
        return json.loads(r.read().decode("utf-8"))


def fetch_pbp(game_id: int) -> dict:
    return _get_json(f"https://api-web.nhle.com/v1/gamecenter/{int(game_id)}/play-by-play", API_HEADERS)


def fetch_sprite(url: str) -> list:
    return _get_json(url, SPRITE_HEADERS)


def _side(team_id, home_id, away_id) -> str | None:
    if team_id is None:
        return None
    if int(team_id) == int(home_id):
        return "HOME"
    if int(team_id) == int(away_id):
        return "AWAY"
    return None


def _other(team: str | None) -> str | None:
    if team == "HOME":
        return "AWAY"
    if team == "AWAY":
        return "HOME"
    return None


def elapsed_s(time_in_period: str) -> float | None:
    try:
        mm, ss = str(time_in_period).split(":")
        return int(mm) * 60 + int(ss)
    except (TypeError, ValueError):
        return None


def remaining_s(period: int, time_in_period: str) -> float | None:
    """Regulation clock remaining. Overtime is left unmapped unless the caller supplies length."""
    elapsed = elapsed_s(time_in_period)
    if elapsed is None or int(period) not in (1, 2, 3):
        return None
    return 1200.0 - elapsed


def truth_events(pbp: dict) -> list[dict]:
    home_id = pbp["homeTeam"]["id"]
    away_id = pbp["awayTeam"]["id"]
    out = []
    for play in pbp.get("plays") or []:
        kind = play.get("typeDescKey")
        if kind not in TRUTH_TYPES:
            continue
        det = play.get("details") if isinstance(play.get("details"), dict) else {}
        period = (play.get("periodDescriptor") or {}).get("number")
        out.append({
            "event_id": play.get("eventId"),
            "type": kind,
            "team": _side(det.get("eventOwnerTeamId"), home_id, away_id),
            "period": int(period) if period else None,
            "time_in_period": play.get("timeInPeriod"),
            "clock_remaining": remaining_s(int(period), play.get("timeInPeriod")) if period else None,
            "x": det.get("xCoord"),
            "y": det.get("yCoord"),
            "home_defending_side": play.get("homeTeamDefendingSide"),
            "highlight_clip": det.get("highlightClip"),
            "sprite_url": play.get("pptReplayUrl"),
        })
    return out


def infer_periods(rows: list[dict]) -> list[int | None]:
    """Period index from scorebug clock resets. Same rule as full_game.nhl_shots_in_video."""
    periods: list[int | None] = []
    per, last = 1, None
    for r in rows:
        c = r.get("clock")
        if c is not None:
            if last is not None and c > last + 300:
                per += 1
            last = c
        periods.append(per if c is not None or last is not None else None)
    return periods


def map_visible_truth(
    truth: list[dict],
    rows: list[dict],
    *,
    clip_event_id: int | None = None,
    clip_period: int | None = None,
) -> tuple[list[dict], list[dict]]:
    """Attach video time to truth events whose clock is visible. Others stay unmapped."""
    periods = infer_periods(rows)
    mapped, unmapped = [], []
    for ev in truth:
        period = ev.get("period")
        clock = ev.get("clock_remaining")
        if clip_period is not None and period is not None and int(period) != int(clip_period):
            unmapped.append({**ev, "reason": "other_period"})
            continue
        if clock is None or period is None:
            unmapped.append({**ev, "reason": "no_regulation_clock"})
            continue
        best = None
        for r, per in zip(rows, periods):
            if r.get("clock") is None:
                continue
            use_period = int(clip_period) if clip_period is not None else per
            if use_period != int(period):
                continue
            d = abs(float(r["clock"]) - float(clock))
            if d <= CLOCK_TOL_S and (best is None or d < best[0]):
                best = (d, float(r["t"]))
        if best is None:
            reason = "clip_event_clock_not_read" if clip_event_id is not None and ev.get("event_id") == int(clip_event_id) else "clock_not_visible"
            unmapped.append({**ev, "reason": reason})
            continue
        mapped.append({**ev, "t_video": best[1], "clock_error_s": best[0]})
    return mapped, unmapped


def _shot_kind(row) -> str | None:
    text = f"{row.get('subtype', '')} {row.get('meta', '')}".upper()
    if "SOG" in text:
        return "shot-on-goal"
    if "WIDE" in text or "MISS" in text:
        return "missed-shot"
    return None


def predictions(events: pd.DataFrame) -> tuple[list[dict], list[dict]]:
    """Detector predictions in NHL types. Scorebug-synthesized rows are excluded."""
    preds, excluded = [], []
    if events is None or not len(events):
        return preds, excluded
    for i, r in events.iterrows():
        meta = str(r.get("meta", "") or "")
        if "synth=scorebug" in meta:
            excluded.append({"index": int(i), "reason": "scorebug_synth", "event": r.get("event"), "t": r.get("t")})
            continue
        kind = str(r.get("event", ""))
        team = str(r.get("team", "") or "") or None
        mapped = None
        if kind == "GOAL":
            mapped = "goal"
        elif kind == "SHOT_ATTEMPT":
            mapped = _shot_kind(r)
            if mapped is None:
                excluded.append({"index": int(i), "reason": "shot_outcome_unknown", "event": kind, "t": r.get("t")})
                continue
        elif kind == "BLOCKED_SHOT":
            mapped = "blocked-shot"
            team = _other(team)  # NHL blocked-shot owner is the shooter
        elif kind == "FACEOFF":
            mapped = "faceoff"
        elif kind == "TURNOVER":
            sub = str(r.get("subtype", "") or "").upper()
            if "TAKEAWAY" in sub or "INTERCEPT" in sub:
                mapped = "takeaway"
            elif "GIVEAWAY" in sub:
                mapped = "giveaway"
                team = _other(team)  # NHL giveaway owner lost the puck
            else:
                excluded.append({"index": int(i), "reason": "turnover_kind_unknown", "event": kind, "t": r.get("t")})
                continue
        else:
            continue
        preds.append({
            "index": int(i),
            "type": mapped,
            "team": team,
            "t": float(r["t"]),
            "x": r.get("x_ft"),
            "y": r.get("y_ft"),
            "source_event": kind,
        })
    return preds, excluded


def clock_window(rows: list[dict]) -> tuple[float, float] | None:
    times = [float(r["t"]) for r in rows if r.get("clock") is not None and r.get("t") is not None]
    if not times:
        return None
    return min(times), max(times)


def split_scored_predictions(preds: list[dict], rows: list[dict]) -> tuple[list[dict], list[dict]]:
    """Predictions outside the readable clock window cannot be graded. Report them separately."""
    window = clock_window(rows)
    if window is None:
        return [], [{**p, "reason": "no_clock_reads"} for p in preds]
    lo, hi = window
    scored, unscored = [], []
    for p in preds:
        if lo <= float(p["t"]) <= hi:
            scored.append(p)
        else:
            unscored.append({**p, "reason": "outside_clock_window", "clock_window_s": [lo, hi]})
    return scored, unscored


def match_events(preds: list[dict], truth: list[dict], window_s: float = MATCH_S) -> dict:
    """Greedy one-to-one matching, closest time first. Same type and same team."""
    pairs = []
    for pi, p in enumerate(preds):
        if p.get("team") not in ("HOME", "AWAY"):
            continue
        for ti, g in enumerate(truth):
            if p["type"] != g["type"] or p["team"] != g.get("team"):
                continue
            dt = abs(float(p["t"]) - float(g["t_video"]))
            if dt <= window_s:
                pairs.append((dt, pi, ti))
    pairs.sort()
    used_p, used_t = set(), set()
    matches = []
    for dt, pi, ti in pairs:
        if pi in used_p or ti in used_t:
            continue
        used_p.add(pi)
        used_t.add(ti)
        matches.append({"pred": pi, "truth": ti, "dt_s": round(dt, 3)})
    by_type = {}
    for kind in TRUTH_TYPES:
        tp = sum(1 for m in matches if preds[m["pred"]]["type"] == kind)
        fp = sum(1 for i, p in enumerate(preds) if p["type"] == kind and i not in used_p)
        # A scored prediction with no team cannot satisfy the same-team rule. Count it as a false positive.
        fn = sum(1 for i, g in enumerate(truth) if g["type"] == kind and i not in used_t)
        prec = tp / (tp + fp) if (tp + fp) else None
        rec = tp / (tp + fn) if (tp + fn) else None
        by_type[kind] = {
            "tp": tp, "fp": fp, "fn": fn,
            "precision": None if prec is None else round(prec, 4),
            "recall": None if rec is None else round(rec, 4),
            "truth_visible": tp + fn,
            "pred": tp + fp,
        }
    return {
        "matches": matches,
        "by_type": by_type,
        "unmatched_predictions": [preds[i] for i in range(len(preds)) if i not in used_p],
        "unmatched_truth": [truth[i] for i in range(len(truth)) if i not in used_t],
        "predictions_missing_team": [p for p in preds if p.get("team") not in ("HOME", "AWAY")],
    }


def coverage(meta: dict | None, pucks: pd.DataFrame | None) -> dict:
    frames = []
    if meta:
        hm = meta.get("h_method") or {}
        frames = list(hm)
        calibrated = sum(1 for v in hm.values() if v and v != "none")
        n = len(hm)
    else:
        calibrated, n = 0, 0
    observed_frames = 0
    puck_frames = 0
    if pucks is not None and len(pucks) and "frame" in pucks.columns:
        puck_frames = int(pucks["frame"].nunique())
        if "observed" in pucks.columns:
            obs = pucks[pucks["observed"].astype(str).str.lower().isin(["true", "1"])]
        else:
            obs = pucks
        observed_frames = int(obs["frame"].nunique()) if len(obs) else 0
    denom = n or puck_frames
    return {
        "frames": n,
        "calibrated_frames": calibrated,
        "calibrated_pct": None if not n else round(100.0 * calibrated / n, 2),
        "observed_puck_frames": observed_frames,
        "observed_puck_pct": None if not denom else round(100.0 * observed_frames / denom, 2),
        "observed_denominator": "calibrated_meta_frames" if n else "puck_frames",
    }


def sprite_to_feet(x, y) -> tuple[float, float]:
    return float(x) / 12.0 - 100.0, float(y) / 12.0 - 42.5


def verify_orientation(pbp_goal: dict, sprite_frames: list) -> dict:
    """Compare the goal's NHL coordinates with the sprite puck nearest the net.

    Period and homeTeamDefendingSide change the NHL sign. Sprite feet use the same
    inches-to-feet conversion as the existing sprite parser. Agreement is required
    before a foot error is reported.
    """
    best = None
    for i, fr in enumerate(sprite_frames or []):
        for key, ent in (fr.get("onIce") or {}).items():
            if str(key) != "1" and ent.get("playerId"):
                continue
            try:
                x, y = sprite_to_feet(ent["x"], ent["y"])
            except (KeyError, TypeError, ValueError):
                continue
            dist = min(abs(x - 89.0), abs(x + 89.0))
            if best is None or dist < best["dist"]:
                best = {"frame": i, "x": x, "y": y, "dist": dist}
    pbp_x = pbp_goal.get("x")
    agree = None
    if best is not None and pbp_x is not None:
        agree = (float(best["x"]) >= 0) == (float(pbp_x) >= 0)
    return {
        "period": pbp_goal.get("period"),
        "home_defending_side": pbp_goal.get("home_defending_side"),
        "pbp_x": pbp_x,
        "pbp_y": pbp_goal.get("y"),
        "sprite_goal_frame": None if best is None else best["frame"],
        "sprite_x": None if best is None else round(best["x"], 2),
        "sprite_y": None if best is None else round(best["y"], 2),
        "sign_agrees": agree,
    }


def sprite_errors(
    sprite_frames: list,
    players: pd.DataFrame | None,
    pucks: pd.DataFrame | None,
    *,
    video_goal_t: float,
    sprite_goal_frame: int,
    orientation_ok: bool,
    alignment_verified: bool,
    hz: float = 10.0,
) -> dict:
    """Median player and puck error in feet, after time alignment. No error if orientation or time failed."""
    if not orientation_ok:
        return {"reported": False, "reason": "orientation_not_verified"}
    if not alignment_verified:
        return {"reported": False, "reason": "time_alignment_not_verified"}
    if players is None or pucks is None or not len(sprite_frames):
        return {"reported": False, "reason": "missing_tracks_or_sprite"}
    puck_err, player_err = [], []
    for i, fr in enumerate(sprite_frames):
        t = video_goal_t + (i - sprite_goal_frame) / hz
        on = fr.get("onIce") or {}
        sprite_players = []
        sprite_puck = None
        for key, ent in on.items():
            try:
                x, y = sprite_to_feet(ent["x"], ent["y"])
            except (KeyError, TypeError, ValueError):
                continue
            if str(key) == "1" or not ent.get("playerId"):
                sprite_puck = (x, y)
            else:
                sprite_players.append((x, y))
        if pucks is not None and len(pucks) and sprite_puck is not None and "t" in pucks.columns:
            near = pucks.iloc[(pucks["t"] - t).abs().argmin()]
            if abs(float(near["t"]) - t) <= 0.15 and np.isfinite(near.get("x_ft", np.nan)):
                puck_err.append(math.hypot(float(near["x_ft"]) - sprite_puck[0], float(near["y_ft"]) - sprite_puck[1]))
        if players is not None and len(players) and sprite_players and "t" in players.columns:
            # Nearest video frame, then nearest player to each sprite skater. Identity is not assumed.
            ft = players.iloc[(players["t"] - t).abs().argmin()]["frame"]
            slab = players[players["frame"] == ft]
            if len(slab) and abs(float(slab.iloc[0]["t"]) - t) <= 0.15:
                used = set()
                for sx, sy in sprite_players:
                    d = np.hypot(slab["foot_x_ft"].to_numpy(float) - sx, slab["foot_y_ft"].to_numpy(float) - sy)
                    order = np.argsort(d)
                    pick = next((int(j) for j in order if int(j) not in used and np.isfinite(d[j])), None)
                    if pick is None:
                        continue
                    used.add(pick)
                    player_err.append(float(d[pick]))
    return {
        "reported": True,
        "puck_median_ft": None if not puck_err else round(float(np.median(puck_err)), 2),
        "puck_n": len(puck_err),
        "player_median_ft": None if not player_err else round(float(np.median(player_err)), 2),
        "player_n": len(player_err),
        "note": "Player error is nearest-foot distance, not identity-matched.",
    }


def evaluate_clip(
    events: pd.DataFrame,
    pbp: dict,
    scorebug_rows: list[dict],
    *,
    clip_event_id: int | None = None,
    clip_period: int | None = None,
    meta: dict | None = None,
    pucks: pd.DataFrame | None = None,
    players: pd.DataFrame | None = None,
    sprite_frames: list | None = None,
    video_goal_t: float | None = None,
    alignment_verified: bool = False,
    shot_crosscheck: list | None = None,
) -> dict:
    truth = truth_events(pbp)
    mapped, unmapped = map_visible_truth(
        truth, scorebug_rows, clip_event_id=clip_event_id, clip_period=clip_period,
    )
    if clip_event_id is not None:
        named = [e for e in mapped if e.get("event_id") == int(clip_event_id)]
        # A goal clip is scored on events whose clock was visible, including the named goal.
        if not named:
            unmapped.append({"event_id": int(clip_event_id), "reason": "named_clip_event_unmapped"})
    preds, excluded = predictions(events)
    preds, unscored_preds = split_scored_predictions(preds, scorebug_rows)
    scored = match_events(preds, mapped)
    unmapped_by_reason: dict[str, int] = {}
    for ev in unmapped:
        unmapped_by_reason[str(ev.get("reason"))] = unmapped_by_reason.get(str(ev.get("reason")), 0) + 1
    orient = None
    feet = {"reported": False, "reason": "no_goal_sprite"}
    if sprite_frames and clip_event_id is not None:
        goal = next((e for e in truth if e.get("event_id") == int(clip_event_id)), None)
        if goal is not None:
            orient = verify_orientation(goal, sprite_frames)
            if video_goal_t is not None and orient.get("sprite_goal_frame") is not None:
                feet = sprite_errors(
                    sprite_frames, players, pucks,
                    video_goal_t=float(video_goal_t),
                    sprite_goal_frame=int(orient["sprite_goal_frame"]),
                    orientation_ok=bool(orient.get("sign_agrees")),
                    alignment_verified=alignment_verified,
                )
            else:
                feet = {"reported": False, "reason": "time_alignment_missing"}
    window = clock_window(scorebug_rows)
    return {
        "match_window_s": MATCH_S,
        "clock_tolerance_s": CLOCK_TOL_S,
        "clock_window_s": None if window is None else [window[0], window[1]],
        "visible_truth": len(mapped),
        "mapped_truth": [
            {"event_id": e.get("event_id"), "type": e.get("type"), "team": e.get("team"),
             "period": e.get("period"), "time_in_period": e.get("time_in_period"),
             "t_video": e.get("t_video"), "clock_error_s": e.get("clock_error_s")}
            for e in mapped
        ],
        "unmapped_truth": len(unmapped),
        "unmapped_by_reason": unmapped_by_reason,
        "unmapped_named": [e for e in unmapped if clip_event_id is not None and e.get("event_id") == int(clip_event_id)],
        "unscored_predictions": unscored_preds,
        "shot_crosscheck": shot_crosscheck,
        "excluded_predictions": excluded,
        "score": scored["by_type"],
        "matches": scored["matches"],
        "predictions_missing_team": scored["predictions_missing_team"],
        "coverage": coverage(meta, pucks),
        "orientation": orient,
        "sprite_error": feet,
        "team_rules": {
            "blocked_shot_nhl_owner": "shooting_team",
            "blocked_shot_prediction_team_flipped": True,
            "giveaway_prediction_team_flipped": True,
            "faceoff_nhl_owner": "winning_team",
        },
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--events", required=True)
    ap.add_argument("--game-id", type=int, required=True)
    ap.add_argument("--scorebug-rows", required=True, help="JSON list of scorebug reads")
    ap.add_argument("--event-id", type=int, default=0)
    ap.add_argument("--period", type=int, default=0)
    ap.add_argument("--meta", default="")
    ap.add_argument("--pucks", default="")
    ap.add_argument("--players", default="")
    ap.add_argument("--video-goal-t", type=float, default=None)
    ap.add_argument("--alignment-verified", action="store_true")
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    pbp = fetch_pbp(args.game_id)
    rows = json.loads(Path(args.scorebug_rows).read_text())
    events = pd.read_csv(args.events)
    meta = json.loads(Path(args.meta).read_text()) if args.meta else None
    pucks = pd.read_csv(args.pucks) if args.pucks else None
    players = pd.read_csv(args.players) if args.players else None
    sprite = None
    if args.event_id:
        goal = next((p for p in pbp.get("plays") or [] if p.get("eventId") == args.event_id), None)
        if goal and goal.get("pptReplayUrl"):
            sprite = fetch_sprite(goal["pptReplayUrl"])
    shot_crosscheck = None
    try:
        import full_game as FG
        side = {pbp["homeTeam"]["id"]: "HOME", pbp["awayTeam"]["id"]: "AWAY"}
        shot_crosscheck = [{"t": t, "team": tm} for t, tm in FG.nhl_shots_in_video({"plays": pbp.get("plays") or []}, rows, side)]
    except Exception as exc:
        shot_crosscheck = {"error": str(exc)}
    report = evaluate_clip(
        events, pbp, rows,
        clip_event_id=args.event_id or None,
        clip_period=args.period or None,
        meta=meta, pucks=pucks, players=players,
        sprite_frames=sprite, video_goal_t=args.video_goal_t,
        alignment_verified=args.alignment_verified,
        shot_crosscheck=shot_crosscheck,
    )
    text = json.dumps(report, indent=2, default=str)
    print(text)
    if args.out:
        Path(args.out).write_text(text)


if __name__ == "__main__":
    main()
