#!/usr/bin/env python3
"""Full git workflow on this week's goal sprites (parquet already extracted).

Order matches render_nhl_broadcast after tracking:
  puck belief → sanitize → detect_events → clip analytics → systems
  → deception opening model → QC flags → gap holdout.
Sprites are 10 Hz ice coordinates, so there is no video homography or YOLO sticks.
"""
from __future__ import annotations

import json
import sys
import urllib.request
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "hockey_research"))

import puck_belief as PB
import qc as HQ
from deception_model import score_opening_sequence
from events import compute_clip_analytics, detect_events, sanitize_puck_tracks
from systems import classify_frame_system


def smooth_systems(sys_rows: list[dict], window: int = 15) -> dict[int, dict]:
    out: dict[int, dict] = {}
    half = window // 2
    n = len(sys_rows)
    for i, r in enumerate(sys_rows):
        lo, hi = max(0, i - half), min(n, i + half + 1)
        win = [sys_rows[j] for j in range(lo, hi) if sys_rows[j].get("def_system") not in (None, "", "INSUFFICIENT")]
        if not win:
            out[int(r["frame"])] = {}
            continue
        def_s = Counter(x["def_system"] for x in win).most_common(1)[0][0]
        off_c = [x["off_system"] for x in win if x.get("off_system") not in (None, "", "INSUFFICIENT")]
        off_s = Counter(off_c).most_common(1)[0][0] if off_c else ""
        rushes = [x["rush"] for x in win if x.get("rush") not in (None, "", "NONE")]
        rush = Counter(rushes).most_common(1)[0][0] if len(rushes) >= max(3, len(win) // 3) else "NONE"
        strength = Counter(x.get("strength", "") for x in win if x.get("strength")).most_common(1)[0][0]
        out[int(r["frame"])] = {
            "def_system": def_s, "off_system": off_s, "rush": rush, "strength": strength,
        }
    return out

HUB = Path("/Users/emilyfehr8/CascadeProjects/hockey-data-hub")
PARQUET = HUB / "data" / "parquet" / "fct_goal_sprites" / "season=20262027" / "part-0.parquet"
OUT = ROOT / "cpb_gap_audit" / "week_sprites"
GID_LO, GID_HI = 2026020486, 2026020546
FEATS = ["num_adv", "nearest_def", "shot_cone", "g_shift", "decep_ang", "gravity_pull", "scorer_dist"]
H = {"User-Agent": "Mozilla/5.0", "Referer": "https://www.nhl.com/", "Origin": "https://www.nhl.com"}


def _get(url: str):
    req = urllib.request.Request(url, headers=H)
    with urllib.request.urlopen(req, timeout=20) as r:
        return json.loads(r.read())


def inches_to_ft(x, y) -> tuple[float, float]:
    return float(x) / 12.0 - 100.0, float(y) / 12.0 - 42.5


def load_meta(game_ids: list[int]) -> dict:
    path = OUT / "pbp_meta.json"
    meta = json.loads(path.read_text()) if path.exists() else {}
    for i, gid in enumerate(game_ids, 1):
        key = str(gid)
        if key in meta and meta[key].get("scorers") is not None:
            continue
        pbp = _get(f"https://api-web.nhle.com/v1/gamecenter/{gid}/play-by-play")
        scorers = {}
        for p in pbp.get("plays", []):
            if p.get("typeDescKey") != "goal":
                continue
            scorers[str(int(p["eventId"]))] = int((p.get("details") or {}).get("scoringPlayerId") or -1)
        meta[key] = {
            "home": pbp["homeTeam"]["abbrev"],
            "away": pbp["awayTeam"]["abbrev"],
            "goalies": [
                int(r["playerId"])
                for r in pbp.get("rosterSpots", [])
                if r.get("positionCode") == "G" and r.get("playerId")
            ],
            "roster": {
                str(int(r["playerId"])): f"{(r.get('firstName') or {}).get('default', '')[:1]}. {(r.get('lastName') or {}).get('default', '')}".strip()
                for r in pbp.get("rosterSpots", [])
                if r.get("playerId")
            },
            "scorers": scorers,
        }
        if i % 15 == 0:
            path.write_text(json.dumps(meta))
            print(f"  pbp {i}/{len(game_ids)}", flush=True)
    path.write_text(json.dumps(meta))
    return meta


def tables(g: pd.DataFrame, home_ab: str, goalies: set[int]):
    puck_rows, pl_rows = [], []
    dec_frames: dict[int, dict] = {}
    for f, fr in g.groupby("frame_index"):
        fi = int(f)
        if len(fr) > 13 or len(fr) < 2:
            continue
        t = round(fi * 0.1, 3)
        players = []
        puck = None
        for r in fr.itertuples(index=False):
            if pd.isna(r.coord_x) or pd.isna(r.coord_y):
                continue
            x, y = inches_to_ft(r.coord_x, r.coord_y)
            if r.entity_type == "puck" or pd.isna(r.player_id):
                puck = (x, y)
                puck_rows.append({"frame": fi, "t": t, "x_ft": x, "y_ft": y, "score": 0.95})
                continue
            pid = int(r.player_id)
            side = "HOME" if r.team_tricode == home_ab else "AWAY"
            role = 3 if pid in goalies else 4
            pl_rows.append({
                "frame": fi, "t": t, "track_id": pid, "player_id": str(pid),
                "team": side, "role_cid": role, "foot_x_ft": x, "foot_y_ft": y,
            })
            players.append({
                "id": pid, "x": x, "y": y,
                "team": "H" if side == "HOME" else "A",
                "role": "G" if role == 3 else "S",
                "num": "" if pd.isna(r.sweater_number) else str(int(r.sweater_number)),
                "is_scorer": False,
            })
        if puck is not None and len(players) >= 6:
            dec_frames[fi] = {"f": fi, "t": t, "p": players, "puck": [puck[0], puck[1]]}
    pk = pd.DataFrame(puck_rows)
    pl = pd.DataFrame(pl_rows)
    return pk, pl, dec_frames


def attack_override(pk: pd.DataFrame, scoring_home: bool) -> dict[str, float] | None:
    if pk is None or len(pk) < 4:
        return None
    end_x = float(np.median(pk.sort_values("frame").tail(8)["x_ft"]))
    gx = -89.0 if end_x < 0 else 89.0
    att = "HOME" if scoring_home else "AWAY"
    other = "AWAY" if att == "HOME" else "HOME"
    return {att: gx, other: -gx}


def system_summary(rows: list[dict]) -> dict | None:
    smoothed = smooth_systems(rows, window=15)
    if not smoothed:
        return None
    ordered = [smoothed[int(r["frame"])] | {"frame": int(r["frame"]), "zone": r.get("zone")} for r in rows if int(r["frame"]) in smoothed]
    usable = [r for r in ordered if r.get("def_system")]
    if not usable:
        return None
    tail = usable[int(len(usable) * 0.55):] or usable
    end = [r for r in tail if str(r.get("zone", "")).startswith("END")] or tail

    def mode(key):
        vals = [r.get(key) for r in end if r.get(key) not in (None, "")]
        return Counter(vals).most_common(1)[0][0] if vals else None

    return {
        "zone": mode("zone"),
        "strength": mode("strength"),
        "def_system": mode("def_system"),
        "off_system": mode("off_system"),
        "rush": mode("rush") or "NONE",
    }


def flat_team(gid, eid, analytics: dict) -> list[dict]:
    rows = []
    summary = analytics.get("summary") or {}
    for tm, a in (analytics.get("teams") or {}).items():
        rows.append({
            "game_id": gid, "event_id": eid, "team": tm, "label": a.get("label"),
            "xG": a.get("xG"), "shots": a.get("shots"), "sog": a.get("sog"),
            "goals": a.get("goals"), "passes_completed": a.get("passes_completed"),
            "pass_completion_pct": a.get("pass_completion_pct"),
            "royal_road_passes": a.get("royal_road_passes"),
            "possession_s": a.get("possession_s"), "oz_time_s": a.get("oz_time_s"),
            "zone_entries_carry": a.get("zone_entries_carry"),
            "tracked_puck_s": summary.get("tracked_puck_s"),
            "loose_puck_s": summary.get("loose_puck_s"),
            "n_audit": len(analytics.get("misclassification_audit") or []),
        })
    return rows


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    df = pd.read_parquet(PARQUET)
    df = df[df["game_id"].between(GID_LO, GID_HI)].copy()
    games = sorted(int(g) for g in df["game_id"].unique())
    print(f"parquet goals={df.groupby(['game_id','event_id']).ngroups} games={len(games)}", flush=True)
    meta = load_meta(games)

    ev_parts, sy_rows, an_rows, plog_rows, qc_rows = [], [], [], [], []
    feat_parts, goal_rows = [], []
    gap_parts = []
    modes = Counter()
    n_ok = n_skip = 0
    filled = 0
    belief_frames = 0

    groups = list(df.groupby(["game_id", "event_id"]))
    if len(sys.argv) > 1:
        groups = groups[: int(sys.argv[1])]
        print(f"limited to {len(groups)} goals", flush=True)
    for i, ((gid, eid), g) in enumerate(groups, 1):
        gid, eid = int(gid), int(eid)
        m = meta.get(str(gid)) or {}
        home = m.get("home") or ""
        goalies = set(int(x) for x in m.get("goalies") or [])
        scorer_id = int((m.get("scorers") or {}).get(str(eid), -1))
        roster = m.get("roster") or {}
        if not home:
            n_skip += 1
            continue
        pk, pl, dec = tables(g, home, goalies)
        if len(pk) < 4 or len(pl) < 20:
            n_skip += 1
            continue
        scoring_home = bool(g["is_scoring_team"].fillna(False).astype(bool).any() and (g.loc[g["is_scoring_team"].fillna(False).astype(bool), "team_tricode"] == home).any())
        # is_scoring_team is true for entities on the scoring team
        sc_tri = g.loc[g["entity_type"].eq("skater") & g["is_scoring_team"].fillna(False), "team_tricode"]
        scoring_home = bool(len(sc_tri) and (sc_tri == home).mean() > 0.5)
        agx = attack_override(pk, scoring_home)
        try:
            belief = PB.run_puck_belief(pk, players_df=pl, fps=10.0, attack_gx=agx)
            merged = PB.merge_belief_with_detections(pk, belief)
            merged = sanitize_puck_tracks(merged, pl)
        except Exception as e:
            print(f"  belief fail {gid}/{eid}: {e}", flush=True)
            n_skip += 1
            continue
        if merged is None or not len(merged):
            n_skip += 1
            continue
        n_ok += 1
        if "observed" in merged.columns:
            obs = merged["observed"].fillna(False).astype(bool)
            filled += int((~obs).sum())
            belief_frames += int(len(merged))
        if "puck_mode" in merged.columns:
            modes.update(merged["puck_mode"].astype(str).value_counts().to_dict())

        ev = detect_events(pl, merged, attack_gx_override=agx)
        if len(ev):
            ev = ev.copy()
            ev["game_id"] = gid
            ev["event_id"] = eid
            ev_parts.append(ev)
            for _, er in ev.sort_values("t").iterrows():
                plog_rows.append({
                    "game_id": gid, "event_id": eid, "t": er["t"], "frame": er["frame"],
                    "team": er.get("team"), "event": er["event"], "subtype": er.get("subtype"),
                    "playlog": f"{er.get('team','')} | {er['event']} {er.get('subtype') or ''}".strip(),
                })
        else:
            ev = pd.DataFrame()

        try:
            analytics = compute_clip_analytics(pl, merged, ev, fps=10.0, home_team=home, away_team=m.get("away") or "AWAY")
            an_rows.extend(flat_team(gid, eid, analytics))
        except Exception as e:
            print(f"  analytics fail {gid}/{eid}: {e}", flush=True)

        sys_rows = []
        pk_by = {int(r.frame): (float(r.x_ft), float(r.y_ft)) for r in merged.itertuples() if np.isfinite(r.x_ft)}
        for f, pf in pl.groupby("frame"):
            sys_rows.append({"frame": int(f), **classify_frame_system(pf, pk_by.get(int(f)))})
        summary = system_summary(sys_rows)
        if summary:
            sy_rows.append({"game_id": gid, "event_id": eid, **summary})

        try:
            flags = HQ.qc_clip(pl, pk, merged, ev if len(ev) else pd.DataFrame(), game_id=gid, clip_id=eid)
            for fl in flags:
                fl["game_id"] = gid
                fl["event_id"] = eid
                qc_rows.append(fl)
        except Exception as e:
            print(f"  qc fail {gid}/{eid}: {e}", flush=True)

        frames = [dec[k] for k in sorted(dec)]
        for fr in frames:
            for p in fr["p"]:
                p["is_scorer"] = p["id"] == scorer_id
        att = "H" if scoring_home else "A"
        scored = score_opening_sequence(
            frames,
            game_id=gid, event_id=eid,
            matchup=f"{m.get('away','?')} @ {home}",
            scoring_team=home if scoring_home else (m.get("away") or ""),
            scorer=roster.get(str(scorer_id), f"#{scorer_id}"),
            att_team=att,
        )
        if scored and scored.get("feats"):
            fdf = pd.DataFrame(scored["feats"])
            fdf["game_id"] = gid
            fdf["event_id"] = eid
            feat_parts.append(fdf)
            goal_rows.append({
                "game_id": gid, "event_id": eid,
                "matchup": scored["matchup"], "scorer": scored["scorer"],
                "scoring_team": scored["scoring_team"], "gx": scored["gx"],
                "n_feats": len(fdf),
                "open_rate": round(float(fdf["is_opening"].mean()), 3),
                "max_decep": float(fdf["decep_ang"].max()),
                "max_pull": float(fdf["gravity_pull"].max()),
                "max_cone": float(fdf["shot_cone"].max()),
            })

        try:
            gaps = PB.evaluate_gap_forecasts(pk, players_df=pl, fps=10.0, min_gap_s=0.12, min_obs_score=0.70, attack_gx=agx)
            if gaps is not None and len(gaps):
                gaps = gaps.copy()
                gaps["game_id"] = gid
                gaps["event_id"] = eid
                gap_parts.append(gaps)
        except Exception as e:
            print(f"  gap fail {gid}/{eid}: {e}", flush=True)

        if i % 40 == 0 or i == len(groups):
            print(f"  {i}/{len(groups)} ok={n_ok} skip={n_skip}", flush=True)

    ev_df = pd.concat(ev_parts, ignore_index=True) if ev_parts else pd.DataFrame()
    sy_df = pd.DataFrame(sy_rows)
    an_df = pd.DataFrame(an_rows)
    if len(ev_df):
        ev_df.to_csv(OUT / "events.csv", index=False)
    if len(sy_df):
        sy_df.to_csv(OUT / "systems.csv", index=False)
    if len(an_df):
        an_df.to_csv(OUT / "analytics.csv", index=False)
    if plog_rows:
        pd.DataFrame(plog_rows).to_csv(OUT / "playlog.csv", index=False)
    if qc_rows:
        pd.DataFrame(qc_rows).to_csv(OUT / "qc_flags.csv", index=False)
    if goal_rows:
        pd.DataFrame(goal_rows).to_csv(OUT / "deception_goals.csv", index=False)
    feats = pd.concat(feat_parts, ignore_index=True) if feat_parts else pd.DataFrame()
    if len(feats):
        feats.to_csv(OUT / "deception_feats.csv", index=False)
    if gap_parts:
        pd.concat(gap_parts, ignore_index=True).to_csv(OUT / "gaps.csv", index=False)

    model = {}
    if len(feats) >= 50 and feats["is_opening"].nunique() > 1:
        hold = feats["game_id"].astype(int) % 5 == 0
        train, test = feats.loc[~hold], feats.loc[hold]
        if len(test) < 20 or test["is_opening"].nunique() < 2:
            train, test = feats, feats.iloc[0:0]
        scaler = StandardScaler()
        Xtr = scaler.fit_transform(train[FEATS].to_numpy(dtype=np.float64))
        ytr = train["is_opening"].to_numpy(dtype=int)
        clf = LogisticRegression(C=0.6, class_weight="balanced", max_iter=500)
        clf.fit(Xtr, ytr)
        weights = {c: round(float(w), 3) for c, w in zip(FEATS, clf.coef_[0])}
        model = {
            "n_train_frames": int(len(train)),
            "n_train_goals": int(train.groupby(["game_id", "event_id"]).ngroups),
            "n_holdout_frames": int(len(test)),
            "n_holdout_goals": int(test.groupby(["game_id", "event_id"]).ngroups) if len(test) else 0,
            "train_open_rate": round(float(ytr.mean()), 3),
            "weights": weights,
            "intercept": round(float(clf.intercept_[0]), 3),
        }
        ptr = clf.predict_proba(Xtr)[:, 1]
        model["train_auc"] = round(float(roc_auc_score(ytr, ptr)), 3)
        model["train_acc"] = round(float(accuracy_score(ytr, ptr >= 0.5)), 3)
        if len(test) and test["is_opening"].nunique() > 1:
            Xte = scaler.transform(test[FEATS].to_numpy(dtype=np.float64))
            yte = test["is_opening"].to_numpy(dtype=int)
            pte = clf.predict_proba(Xte)[:, 1]
            model["holdout_auc"] = round(float(roc_auc_score(yte, pte)), 3)
            model["holdout_acc"] = round(float(accuracy_score(yte, pte >= 0.5)), 3)
            model["holdout_open_rate"] = round(float(yte.mean()), 3)
        (OUT / "opening_model.json").write_text(json.dumps(model, indent=2))

    gaps = pd.concat(gap_parts, ignore_index=True) if gap_parts else pd.DataFrame()
    cpb = PB.summarize_gap_forecasts(gaps) if len(gaps) else {"n_gaps": 0}
    real = ev_df[ev_df["event"] != "_NONE"] if len(ev_df) and "event" in ev_df.columns else ev_df
    summary = {
        "games": len(games),
        "goals_ok": n_ok,
        "goals_skip": n_skip,
        "events": int(len(real)),
        "event_counts": real["event"].value_counts().to_dict() if len(real) else {},
        "systems": int(len(sy_df)),
        "def_system_counts": sy_df["def_system"].value_counts().to_dict() if len(sy_df) else {},
        "off_system_counts": sy_df["off_system"].value_counts().to_dict() if len(sy_df) else {},
        "rush_counts": sy_df["rush"].value_counts().to_dict() if len(sy_df) else {},
        "belief_frames": belief_frames,
        "belief_filled": filled,
        "belief_modes": dict(modes),
        "analytics_rows": int(len(an_df)),
        "qc_flags": int(len(qc_rows)),
        "qc_refine": int(sum(1 for r in qc_rows if r.get("severity") == "refine")),
        "deception_goals": len(goal_rows),
        "opening_model": model,
        "cpb": cpb,
        "xg_sum": {
            "HOME": round(float(an_df.loc[an_df.team == "HOME", "xG"].sum()), 2) if len(an_df) else 0,
            "AWAY": round(float(an_df.loc[an_df.team == "AWAY", "xG"].sum()), 2) if len(an_df) else 0,
        },
    }
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2, default=str))
    brief = {k: summary[k] for k in ("games", "goals_ok", "events", "systems", "belief_frames", "belief_filled", "qc_flags", "qc_refine", "deception_goals", "opening_model", "xg_sum")}
    brief["cpb_lt10"] = None if not cpb.get("n_gaps") else round(cpb["frac_err_lt_10ft"], 3)
    brief["event_counts"] = summary["event_counts"]
    print(json.dumps(brief, indent=2), flush=True)


if __name__ == "__main__":
    main()
