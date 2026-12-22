"""Deception & Numerical-Advantage Opening Mini-Model on 10 Hz NHL EDGE Goal Sprites.

Quantifies how attacking teams use numerical overloads, defender gravity pull, and
carrier-vs-pass vector deception to open high-danger shooting corridors and score goals.

Trains a lightweight interpretable logistic opening model (P(High-Danger Opening)) across
real NHL goal sequences and exports a clean, editorial interactive HTML5 explorer.
"""
from __future__ import annotations

import json
import math
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

RESEARCH = Path("/Users/emilyfehr8/CascadeProjects/weights/hockey/research_features/nhl_season_sprites_v2")
OUT_HTML = Path("/Users/emilyfehr8/CascadeProjects/weights/hockey/runs/deception_opening_explorer.html")
H = {"User-Agent": "Mozilla/5.0", "Referer": "https://www.nhl.com/", "Origin": "https://www.nhl.com"}


def _get_json(url: str):
    with urllib.request.urlopen(urllib.request.Request(url, headers=H), timeout=20) as r:
        return json.loads(r.read())


def _shot_cone_open_deg(shooter_xy: tuple[float, float], gx: float, def_pts: np.ndarray) -> float:
    """Compute unobstructed angular width (deg) of the shot corridor to the 6 ft net."""
    sx, sy = shooter_xy
    a_lo = math.atan2(-3.0 - sy, gx - sx)
    a_hi = math.atan2(3.0 - sy, gx - sx)
    if a_lo > a_hi:
        a_lo, a_hi = a_hi, a_lo
    total_rad = a_hi - a_lo
    if total_rad <= 1e-5:
        return 0.0
    # Sample 24 rays across the net width; check if any defender (radius 1.6 ft) blocks the ray
    rays = np.linspace(a_lo, a_hi, 24)
    dist_net = math.hypot(gx - sx, -sy)
    open_cnt = 0
    for ang in rays:
        ux, uy = math.cos(ang), math.sin(ang)
        blocked = False
        for dx, dy in def_pts:
            rx, ry = dx - sx, dy - sy
            proj = rx * ux + ry * uy
            if 1.0 < proj < dist_net:
                perp = abs(rx * (-uy) + ry * ux)
                if perp <= 1.65:
                    blocked = True
                    break
        if not blocked:
            open_cnt += 1
    return math.degrees(total_rad) * (open_cnt / len(rays))


def fetch_and_analyze_goal(game_id: int, event_id: int) -> dict | None:
    """Fetch 10 Hz NHL sprite tracking for a goal and compute per-frame deception & opening features."""
    try:
        pbp = _get_json(f"https://api-web.nhle.com/v1/gamecenter/{game_id}/play-by-play")
        home_id = pbp["homeTeam"]["id"]
        home_ab = pbp["homeTeam"]["abbrev"]
        away_ab = pbp["awayTeam"]["abbrev"]
        goalie_ids = {int(r["playerId"]) for r in pbp.get("rosterSpots", []) if r.get("positionCode") == "G" and r.get("playerId")}
        roster = {
            int(r["playerId"]): f"{r.get('firstName', {}).get('default', '')[:1]}. {r.get('lastName', {}).get('default', '')}"
            for r in pbp.get("rosterSpots", []) if r.get("playerId")
        }
        plays = [p for p in pbp["plays"] if p.get("eventId") == event_id]
        if not plays or not plays[0].get("pptReplayUrl"):
            return None
        play = plays[0]
        scorer_id = int(play.get("details", {}).get("scoringPlayerId", -1))
        scoring_team_id = int(play.get("details", {}).get("eventOwnerTeamId", -1))
        att_team = "H" if scoring_team_id == home_id else "A"
        def_team = "A" if att_team == "H" else "H"
        raw_frames = _get_json(play["pptReplayUrl"])
    except Exception:
        return None

    # Parse 10 Hz frames
    frames = []
    for fi, fr in enumerate(raw_frames):
        on = fr.get("onIce", {})
        if len(on) > 13 or len(on) < 6:
            continue
        players, puck = [], None
        for ek, ent in on.items():
            xf, yf = float(ent["x"]) / 12.0 - 100.0, float(ent["y"]) / 12.0 - 42.5
            pid = ent.get("playerId")
            if str(ek) == "1" or not pid:
                puck = [xf, yf]
            else:
                players.append({
                    "id": int(pid),
                    "x": xf, "y": yf,
                    "team": "H" if ent.get("teamId") == home_id else "A",
                    "role": "G" if int(pid) in goalie_ids else "S",
                    "num": ent.get("sweaterNumber", ""),
                    "is_scorer": int(pid) == scorer_id,
                })
        if puck is not None:
            frames.append({"f": fi, "t": round(fi * 0.1, 1), "p": players, "puck": puck})

    if len(frames) < 25:
        return None

    scored = score_opening_sequence(
        frames,
        game_id=game_id,
        event_id=event_id,
        matchup=f"{away_ab} @ {home_ab}",
        scoring_team=home_ab if att_team == "H" else away_ab,
        scorer=roster.get(scorer_id, f"#{scorer_id}"),
        att_team=att_team,
    )
    return scored


def score_opening_sequence(
    frames: list[dict],
    *,
    game_id: int = 0,
    event_id: int = 0,
    matchup: str = "",
    scoring_team: str = "",
    scorer: str = "",
    att_team: str = "H",
) -> dict | None:
    """Deception / numerical-opening features on already-parsed 10 Hz sprite frames."""
    if len(frames) < 25:
        return None
    def_team = "A" if att_team == "H" else "H"

    # Determine attacking net gx (-89 or +89) from puck position at the end of the clip
    end_x = float(np.median([fr["puck"][0] for fr in frames[-8:]]))
    gx = -89.0 if end_x < 0 else 89.0

    # Find shot release frame (last frame before puck crosses goal line or reaches min dist to net)
    goal_idx = len(frames) - 1
    for i in range(len(frames) - 1, max(5, len(frames) - 35), -1):
        px, py = frames[i]["puck"]
        if abs(px - gx) <= 4.0 and abs(py) <= 4.5:
            goal_idx = i
            break
    # Keep window: 5.5 seconds before goal -> 1.0s after goal
    lo = max(0, goal_idx - 55)
    hi = min(len(frames), goal_idx + 10)
    frames = frames[lo:hi]
    goal_rel = goal_idx - lo

    # Compute velocities per player & puck (0.2s central difference)
    pos_by_id: dict[int, dict[int, tuple[float, float]]] = {}
    for k, fr in enumerate(frames):
        for p in fr["p"]:
            pos_by_id.setdefault(p["id"], {})[k] = (p["x"], p["y"])

    # Compute per-frame deception & numerical-advantage features
    feat_rows = []
    out_frames = []
    prev_carrier = None
    last_deception_ang = 0.0
    last_pass_vec = None
    goalie_y_hist: list[float] = []

    for k, fr in enumerate(frames):
        px, py = fr["puck"]
        att_s = [p for p in fr["p"] if p["team"] == att_team and p["role"] == "S"]
        def_s = [p for p in fr["p"] if p["team"] == def_team and p["role"] == "S"]
        def_g = [p for p in fr["p"] if p["team"] == def_team and p["role"] == "G"]
        def_pts = np.array([[p["x"], p["y"]] for p in def_s], dtype=np.float64) if def_s else np.zeros((0, 2))

        # Goalie lateral displacement over last 0.8s
        gy = float(def_g[0]["y"]) if def_g else 0.0
        goalie_y_hist.append(gy)
        g_shift = abs(gy - goalie_y_hist[max(0, k - 8)]) if len(goalie_y_hist) > 1 else 0.0

        # Identify scorer (or nearest attacker to net) & puck carrier
        scorer_p = next((p for p in att_s if p["is_scorer"]), None)
        if scorer_p is None and att_s:
            scorer_p = min(att_s, key=lambda p: math.hypot(p["x"] - gx, p["y"]))
        sx, sy = (scorer_p["x"], scorer_p["y"]) if scorer_p else (px, py)

        carrier = min(att_s, key=lambda p: math.hypot(p["x"] - px, p["y"] - py)) if att_s else None
        c_dist = math.hypot(carrier["x"] - px, carrier["y"] - py) if carrier else 99.0

        # Carrier-vs-Pass Vector Divergence (Deception Angle!)
        decep_ang = last_deception_ang * 0.86  # smooth decay
        if carrier and c_dist <= 6.5:
            if prev_carrier is not None and prev_carrier["id"] != carrier["id"]:
                # Pass completed from prev_carrier -> carrier!
                p_vec = np.array([carrier["x"] - prev_carrier["x"], carrier["y"] - prev_carrier["y"]])
                p_len = float(np.linalg.norm(p_vec))
                # Prev carrier's skating heading at release
                pk_idx = prev_carrier["k"]
                p_prev = pos_by_id.get(prev_carrier["id"], {}).get(max(0, pk_idx - 2))
                p_curr = pos_by_id.get(prev_carrier["id"], {}).get(pk_idx)
                if p_len >= 8.0 and p_prev and p_curr:
                    h_vec = np.array([p_curr[0] - p_prev[0], p_curr[1] - p_prev[1]])
                    h_len = float(np.linalg.norm(h_vec))
                    if h_len >= 0.4:
                        cos_a = float(np.clip(np.dot(p_vec, h_vec) / (p_len * h_len), -1.0, 1.0))
                        decep_ang = math.degrees(math.acos(cos_a))
                        last_pass_vec = {
                            "x1": round(prev_carrier["x"], 1), "y1": round(prev_carrier["y"], 1),
                            "x2": round(carrier["x"], 1), "y2": round(carrier["y"], 1),
                            "hx": round(prev_carrier["x"] + h_vec[0] * 3.5, 1),
                            "hy": round(prev_carrier["y"] + h_vec[1] * 3.5, 1),
                            "ang": round(decep_ang, 0), "k": k,
                        }
            prev_carrier = {"id": carrier["id"], "x": carrier["x"], "y": carrier["y"], "k": k}
        last_deception_ang = decep_ang

        # Defender Gravity Pull: how fast defenders are moving TOWARD puck & AWAY from scorer
        grav_vecs = []
        pull_scores = []
        for dp in def_s:
            p0 = pos_by_id.get(dp["id"], {}).get(max(0, k - 2))
            if p0 is None:
                continue
            vx, vy = (dp["x"] - p0[0]) / 0.2, (dp["y"] - p0[1]) / 0.2
            v_mag = math.hypot(vx, vy)
            if v_mag < 2.0:
                continue
            # Unit vector toward puck
            d_puck = math.hypot(px - dp["x"], py - dp["y"])
            if d_puck > 2.0:
                to_puck = ((px - dp["x"]) * vx + (py - dp["y"]) * vy) / d_puck
                # Away from scorer
                d_scr = math.hypot(sx - dp["x"], sy - dp["y"])
                away_scr = -(((sx - dp["x"]) * vx + (sy - dp["y"]) * vy) / max(d_scr, 1.0)) if d_scr > 2.0 else 0.0
                if to_puck > 3.0:
                    pull_scores.append(max(0.0, to_puck) + 0.5 * max(0.0, away_scr))
                    grav_vecs.append([round(dp["x"], 1), round(dp["y"], 1), round(dp["x"] + vx * 0.35, 1), round(dp["y"] + vy * 0.35, 1)])
        gravity_pull = float(np.mean(pull_scores)) if pull_scores else 0.0

        # Numerical Advantage around Scorer / Weak-Side Pocket (18 ft radius around scorer)
        att_near = sum(1 for p in att_s if math.hypot(p["x"] - sx, p["y"] - sy) <= 18.0)
        def_near = sum(1 for p in def_s if math.hypot(p["x"] - sx, p["y"] - sy) <= 18.0)
        num_adv = att_near - def_near

        # Strong-side vs weak-side overload (same side of y=0 as puck vs opposite)
        p_side = 1 if py >= 0 else -1
        att_strong = sum(1 for p in att_s if (1 if p["y"] >= 0 else -1) == p_side and abs(p["x"] - gx) < 60)
        def_strong = sum(1 for p in def_s if (1 if p["y"] >= 0 else -1) == p_side and abs(p["x"] - gx) < 60)

        # Nearest defender to scorer & unobstructed shot cone width (deg)
        nearest_def = float(np.min(np.hypot(def_pts[:, 0] - sx, def_pts[:, 1] - sy))) if len(def_pts) else 25.0
        shot_cone = _shot_cone_open_deg((sx, sy), gx, def_pts)
        scorer_dist = math.hypot(gx - sx, sy)

        # Target label for mini-model training: high-danger opening right before goal (within 1.0s of goal & open)
        is_opening = int((goal_rel - 10 <= k <= goal_rel) and (scorer_dist <= 38.0) and (shot_cone >= 4.0 or nearest_def >= 5.5))

        feat_rows.append({
            "k": k, "t": round(k * 0.1, 1),
            "num_adv": num_adv, "nearest_def": round(nearest_def, 1),
            "shot_cone": round(shot_cone, 1), "g_shift": round(g_shift, 1),
            "decep_ang": round(decep_ang, 0), "gravity_pull": round(gravity_pull, 1),
            "scorer_dist": round(scorer_dist, 1), "att_strong": att_strong, "def_strong": def_strong,
            "is_opening": is_opening,
        })
        out_frames.append({
            "k": k, "t": round(k * 0.1, 1),
            "p": [{"x": round(p["x"], 1), "y": round(p["y"], 1), "t": p["team"], "r": p["role"], "n": p["num"], "s": int(p["is_scorer"])} for p in fr["p"]],
            "puck": [round(px, 1), round(py, 1)],
            "sx": round(sx, 1), "sy": round(sy, 1),
            "grav": grav_vecs,
            "pass_v": last_pass_vec if (last_pass_vec and 0 <= k - last_pass_vec["k"] <= 16) else None,
        })

    return {
        "game_id": game_id, "event_id": event_id,
        "matchup": matchup,
        "scoring_team": scoring_team,
        "scorer": scorer,
        "att_team": att_team, "gx": gx, "goal_k": goal_rel,
        "frames": out_frames, "feats": feat_rows,
    }


def main() -> None:
    ev = pd.read_csv(RESEARCH / "nhl_goal_events.csv")
    # Pick 5 diverse goals with rich passing/royal-road/one-timer sequences
    cands = (
        ev.groupby(["game_id", "event_id"])["event"]
        .apply(lambda s: ("ROYAL_ROAD_PASS" in set(s)) + ("ONE_TIMER" in set(s)) + ("PASS_COMPLETE" in set(s)) + ("ZONE_ENTRY" in set(s)))
        .reset_index(name="rich")
        .sort_values("rich", ascending=False)
        .drop_duplicates("game_id")
    )

    goals = []
    for _, row in cands.head(12).iterrows():
        g = fetch_and_analyze_goal(int(row["game_id"]), int(row["event_id"]))
        if g is not None:
            goals.append(g)
            print(f"Loaded {g['matchup']} ({g['game_id']}/{g['event_id']}) · {g['scorer']} ({len(g['frames'])} frames)")
        if len(goals) >= 5:
            break

    assert goals, "No goals loaded!"

    # Train lightweight interpretable Logistic Opening Model across all goal frames
    feat_cols = ["num_adv", "nearest_def", "shot_cone", "g_shift", "decep_ang", "gravity_pull", "scorer_dist"]
    all_df = pd.concat([pd.DataFrame(g["feats"]) for g in goals], ignore_index=True)
    X = all_df[feat_cols].to_numpy(dtype=np.float64)
    y = all_df["is_opening"].to_numpy(dtype=int)

    scaler = StandardScaler()
    Xs = scaler.fit_transform(X)
    clf = LogisticRegression(C=0.6, class_weight="balanced", max_iter=500)
    clf.fit(Xs, y)

    weights = {c: round(float(w), 3) for c, w in zip(feat_cols, clf.coef_[0])}
    print("MINI-MODEL WEIGHTS (standardized):", weights)

    # Score every frame in every goal + build plain-English tactical summary
    for g in goals:
        df_g = pd.DataFrame(g["feats"])
        probs = clf.predict_proba(scaler.transform(df_g[feat_cols].to_numpy(dtype=np.float64)))[:, 1]
        for i, p_val in enumerate(probs):
            g["feats"][i]["p_open"] = round(float(p_val) * 100.0, 1)
            # Composite Deception Index (0..100)
            f = g["feats"][i]
            d_idx = min(100.0, 0.45 * min(90.0, f["decep_ang"]) + 2.5 * f["gravity_pull"] + 6.0 * f["g_shift"] + 8.0 * max(0, f["num_adv"]))
            g["feats"][i]["decep_idx"] = round(d_idx, 1)

        # Summary delta: 2.0s before goal -> goal moment
        k_g = g["goal_k"]
        k_pre = max(0, k_g - 20)
        f_pre, f_goal = g["feats"][k_pre], g["feats"][k_g]
        max_decep = max(x["decep_ang"] for x in g["feats"][max(0, k_g - 25) : k_g + 1])
        max_pull = max(x["gravity_pull"] for x in g["feats"][max(0, k_g - 25) : k_g + 1])
        g["summary"] = {
            "p_pre": f_pre["p_open"], "p_goal": f_goal["p_open"],
            "cone_pre": f_pre["shot_cone"], "cone_goal": f_goal["shot_cone"],
            "def_goal": f_goal["nearest_def"], "num_adv": f_goal["num_adv"],
            "max_decep_ang": round(max_decep, 0), "max_pull": round(max_pull, 1),
            "g_shift": f_goal["g_shift"],
        }

    html = TEMPLATE.replace("__GOALS__", json.dumps(goals)).replace("__WEIGHTS__", json.dumps(weights))
    OUT_HTML.parent.mkdir(parents=True, exist_ok=True)
    OUT_HTML.write_text(html)
    print("SAVED_OK:", OUT_HTML)


TEMPLATE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><title>NHL Deception & Numerical Opening Model</title>
<style>
*{box-sizing:border-box}
body{margin:0;background:#0b101b;color:#e2e8f0;font-family:-apple-system,BlinkMacSystemFont,"SF Pro Text",Inter,sans-serif;-webkit-font-smoothing:antialiased}
header{display:flex;justify-content:space-between;align-items:center;padding:16px 24px;border-bottom:1px solid rgba(255,255,255,.08);background:#0f1523}
h1{margin:0;font-size:16px;font-weight:600;letter-spacing:-.01em}
.sub{font-size:12px;color:#94a3b8;margin-top:2px}
#tabs{display:flex;gap:8px;flex-wrap:wrap}
.tab{background:#161f33;border:1px solid rgba(255,255,255,.09);color:#cbd5e1;padding:7px 12px;border-radius:8px;font-size:12px;cursor:pointer;font-weight:500}
.tab.active{background:#f8fafc;color:#0f172a;border-color:#f8fafc;font-weight:600}
main{display:grid;grid-template-columns:1fr 340px;gap:18px;padding:18px 24px;max-width:1420px;margin:0 auto}
.card{background:#111827;border:1px solid rgba(255,255,255,.08);border-radius:12px;padding:14px}
canvas{display:block;width:100%;border-radius:10px}
#controls{display:flex;align-items:center;gap:12px;margin-top:12px}
button.btn{background:#f8fafc;color:#0f172a;border:0;padding:7px 14px;border-radius:7px;font-size:12px;font-weight:600;cursor:pointer}
input[type=range]{flex:1;accent-color:#f8fafc}
.clock{font-size:12px;color:#94a3b8;font-variant-numeric:tabular-nums;min-width:74px;text-align:right}
.kpis{display:grid;grid-template-columns:1fr 1fr;gap:8px;margin-top:10px}
.kpi{background:#0b101b;border:1px solid rgba(255,255,255,.07);border-radius:9px;padding:10px 12px}
.kpi .lbl{font-size:10px;text-transform:uppercase;letter-spacing:.06em;color:#64748b;font-weight:600}
.kpi .val{font-size:20px;font-weight:600;margin-top:3px;font-variant-numeric:tabular-nums}
.kpi .dlt{font-size:11px;color:#94a3b8;margin-top:2px}
.sec{font-size:10px;text-transform:uppercase;letter-spacing:.07em;color:#64748b;font-weight:700;margin:14px 0 8px}
.row{display:flex;justify-content:space-between;align-items:center;padding:6px 0;border-bottom:1px solid rgba(255,255,255,.06);font-size:12px}
.row:last-child{border-bottom:0}
.bar-bg{width:105px;height:6px;background:#1e293b;border-radius:3px;overflow:hidden}
.bar-fg{height:100%;border-radius:3px}
.legend{display:flex;gap:14px;font-size:11px;color:#94a3b8;margin-top:8px;flex-wrap:wrap}
.dot{display:inline-block;width:8px;height:8px;border-radius:50%;margin-right:5px;vertical-align:middle}
</style></head><body>
<header>
  <div><h1>Deception &amp; Numerical Opening Model</h1><div class="sub">10 Hz NHL EDGE Tracking · Defender Gravity, Passing-Vector Deception &amp; Shot-Corridor Opening</div></div>
  <div id="tabs"></div>
</header>
<main>
  <div>
    <div class="card">
      <canvas id="rink" width="960" height="440"></canvas>
      <div class="legend">
        <span><i class="dot" style="background:#ef4444"></i>Attacking</span>
        <span><i class="dot" style="background:#3b82f6"></i>Defending</span>
        <span><i class="dot" style="background:#10b981"></i>Open Shot Corridor</span>
        <span><i class="dot" style="background:#f59e0b"></i>Defender Gravity Pull</span>
        <span><i class="dot" style="background:#cbd5e1"></i>Skating Heading vs Pass Angle</span>
      </div>
      <div id="controls">
        <button class="btn" id="playBtn">Pause</button>
        <input type="range" id="scrub" min="0" max="60" value="0">
        <span class="clock" id="clock">0.0 s</span>
      </div>
    </div>
    <div class="card" style="margin-top:14px">
      <div class="sec" style="margin-top:0">Opening Probability P(Open) &amp; Deception Index Timeline</div>
      <canvas id="chart" width="960" height="135"></canvas>
    </div>
  </div>
  <div class="card">
    <div id="gTitle" style="font-size:15px;font-weight:600"></div>
    <div id="gSub" style="font-size:12px;color:#94a3b8;margin-top:2px"></div>
    <div class="kpis">
      <div class="kpi"><div class="lbl">Opening Prob</div><div class="val" id="kProb">--</div><div class="dlt" id="kProbD"></div></div>
      <div class="kpi"><div class="lbl">Shot Corridor</div><div class="val" id="kCone">--</div><div class="dlt" id="kConeD"></div></div>
      <div class="kpi"><div class="lbl">Local Numbers</div><div class="val" id="kNum">--</div><div class="dlt" id="kDefD"></div></div>
      <div class="kpi"><div class="lbl">Deception Angle</div><div class="val" id="kDec">--</div><div class="dlt" id="kPullD"></div></div>
    </div>
    <div class="sec">How The Opening Was Created</div>
    <div id="explain" style="font-size:12px;line-height:1.55;color:#cbd5e1;background:#0b101b;padding:10px 12px;border-radius:8px;border:1px solid rgba(255,255,255,.07)"></div>
    <div class="sec">Trained Mini-Model Feature Weights</div>
    <div id="weights"></div>
  </div>
</main>
<script>
const GOALS = __GOALS__;
const WEIGHTS = __WEIGHTS__;
let gi = 0, fi = 0, playing = true, lastTs = 0;

const rc = document.getElementById('rink'), rg = rc.getContext('2d');
const cc = document.getElementById('chart'), cg = cc.getContext('2d');
const scrub = document.getElementById('scrub');

function buildTabs() {
  const el = document.getElementById('tabs');
  el.innerHTML = GOALS.map((g, i) => `<button class="tab ${i===gi?'active':''}" onclick="selectGoal(${i})">${g.matchup} · ${g.scorer}</button>`).join('');
}
function buildWeights() {
  const names = {shot_cone:'Open Shot Cone (°)', nearest_def:'Nearest Defender (ft)', num_adv:'Local Numerical Adv', decep_ang:'Carrier-Pass Deception (°)', gravity_pull:'Defender Gravity Pull', g_shift:'Goalie Lateral Shift', scorer_dist:'Distance to Net (ft)'};
  const maxW = Math.max(...Object.values(WEIGHTS).map(Math.abs), 0.1);
  document.getElementById('weights').innerHTML = Object.entries(WEIGHTS).sort((a,b)=>Math.abs(b[1])-Math.abs(a[1])).map(([k,w])=>{
    const pct = Math.round(Math.abs(w)/maxW*100);
    const col = w >= 0 ? '#10b981' : '#f43f5e';
    return `<div class="row"><span>${names[k]||k}</span><div style="display:flex;align-items:center;gap:8px"><div class="bar-bg"><div class="bar-fg" style="width:${pct}%;background:${col}"></div></div><span style="width:38px;text-align:right;font-variant-numeric:tabular-nums;color:#94a3b8">${w>=0?'+':''}${w.toFixed(2)}</span></div></div>`;
  }).join('');
}

window.selectGoal = function(i) {
  gi = i; fi = 0;
  scrub.max = GOALS[gi].frames.length - 1;
  buildTabs();
  const g = GOALS[gi], s = g.summary;
  document.getElementById('gTitle').textContent = `${g.scoring_team} Goal · ${g.scorer}`;
  document.getElementById('gSub').textContent = `${g.matchup} · Game ${g.game_id} · Event ${g.event_id}`;
  document.getElementById('explain').innerHTML =
    `In the final 2.0s before release, defender gravity pull peaked at <b>${s.max_pull} ft/s</b> with a <b>${s.max_decep_ang}°</b> carrier-vs-pass deception angle and <b>${s.g_shift} ft</b> lateral goalie shift. ` +
    `Shot corridor widened from <b>${s.cone_pre}° → ${s.cone_goal}°</b> (${s.def_goal} ft defender separation, local numbers <b>${s.num_adv>=0?'+':''}${s.num_adv}</b>), driving <b>P(Opening)</b> from <b>${s.p_pre}% → ${s.p_goal}%</b>.`;
  draw();
};

function sx(x) { return 34 + (x + 100) / 200 * (rc.width - 68); }
function sy(y) { return 24 + (y + 42.5) / 85 * (rc.height - 48); }

function drawRink() {
  rg.fillStyle = '#f8fafc'; rg.fillRect(0, 0, rc.width, rc.height);
  rg.strokeStyle = '#cbd5e1'; rg.lineWidth = 2;
  rg.strokeRect(sx(-100), sy(-42.5), sx(100)-sx(-100), sy(42.5)-sy(-42.5));
  rg.strokeStyle = 'rgba(220,38,38,.55)'; rg.lineWidth = 2;
  rg.beginPath(); rg.moveTo(sx(0), sy(-42.5)); rg.lineTo(sx(0), sy(42.5)); rg.stroke();
  for (const x of [-89, 89]) { rg.beginPath(); rg.moveTo(sx(x), sy(-42.5)); rg.lineTo(sx(x), sy(42.5)); rg.stroke(); }
  rg.strokeStyle = 'rgba(37,99,235,.55)'; rg.lineWidth = 4;
  for (const x of [-25, 25]) { rg.beginPath(); rg.moveTo(sx(x), sy(-42.5)); rg.lineTo(sx(x), sy(42.5)); rg.stroke(); }
  rg.strokeStyle = 'rgba(220,38,38,.25)'; rg.lineWidth = 1.5;
  const r = 15 * (rc.width - 68) / 200;
  for (const [cx, cy] of [[-69,-22],[-69,22],[69,-22],[69,22]]) { rg.beginPath(); rg.arc(sx(cx), sy(cy), r, 0, 2*Math.PI); rg.stroke(); }
}

function draw() {
  const g = GOALS[gi], fr = g.frames[fi], ft = g.feats[fi];
  drawRink();

  // 1) Open shot corridor cone from scorer to net
  rg.fillStyle = ft.p_open >= 55 ? 'rgba(16,185,129,0.22)' : 'rgba(16,185,129,0.09)';
  rg.beginPath();
  rg.moveTo(sx(fr.sx), sy(fr.sy));
  rg.lineTo(sx(g.gx), sy(-3.0));
  rg.lineTo(sx(g.gx), sy(3.0));
  rg.closePath();
  rg.fill();

  // 2) Carrier heading vs pass deception vector
  if (fr.pass_v) {
    const pv = fr.pass_v;
    rg.setLineDash([5, 4]); rg.strokeStyle = '#64748b'; rg.lineWidth = 2;
    rg.beginPath(); rg.moveTo(sx(pv.x1), sy(pv.y1)); rg.lineTo(sx(pv.hx), sy(pv.hy)); rg.stroke();
    rg.setLineDash([]); rg.strokeStyle = '#0f172a'; rg.lineWidth = 2;
    rg.beginPath(); rg.moveTo(sx(pv.x1), sy(pv.y1)); rg.lineTo(sx(pv.x2), sy(pv.y2)); rg.stroke();
  }

  // 3) Defender gravity pull vectors
  rg.strokeStyle = '#f59e0b'; rg.lineWidth = 2.5;
  for (const [x1,y1,x2,y2] of fr.grav) {
    rg.beginPath(); rg.moveTo(sx(x1), sy(y1)); rg.lineTo(sx(x2), sy(y2)); rg.stroke();
  }

  // 4) Players
  for (const p of fr.p) {
    const isAtt = p.t === g.att_team;
    rg.beginPath(); rg.arc(sx(p.x), sy(p.y), p.s ? 10 : (p.r==='G'?9:8), 0, 2*Math.PI);
    rg.fillStyle = isAtt ? '#ef4444' : '#2563eb'; rg.fill();
    rg.strokeStyle = p.s ? '#10b981' : '#ffffff'; rg.lineWidth = p.s ? 3 : 2; rg.stroke();
    rg.fillStyle = '#fff'; rg.font = 'bold 9px -apple-system,sans-serif'; rg.textAlign = 'center'; rg.textBaseline = 'middle';
    rg.fillText(p.r==='G'?'G':(p.n||''), sx(p.x), sy(p.y));
  }

  // 5) Puck
  rg.beginPath(); rg.arc(sx(fr.puck[0]), sy(fr.puck[1]), 4.5, 0, 2*Math.PI);
  rg.fillStyle = '#0f172a'; rg.fill();

  // KPIs
  document.getElementById('kProb').textContent = ft.p_open.toFixed(0) + '%';
  document.getElementById('kProbD').textContent = fi >= g.goal_k ? 'Goal release' : `${((g.goal_k-fi)*0.1).toFixed(1)}s before goal`;
  document.getElementById('kCone').textContent = ft.shot_cone.toFixed(1) + '°';
  document.getElementById('kConeD').textContent = `${ft.scorer_dist.toFixed(0)} ft from net`;
  document.getElementById('kNum').textContent = (ft.num_adv>=0?'+':'') + ft.num_adv;
  document.getElementById('kDefD').textContent = `Nearest def ${ft.nearest_def.toFixed(1)} ft`;
  document.getElementById('kDec').textContent = ft.decep_ang.toFixed(0) + '°';
  document.getElementById('kPullD').textContent = `Gravity pull ${ft.gravity_pull.toFixed(1)} ft/s`;
  document.getElementById('clock').textContent = `${fr.t.toFixed(1)} s`;
  scrub.value = fi;

  // Timeline chart
  cg.fillStyle = '#0b101b'; cg.fillRect(0, 0, cc.width, cc.height);
  const n = g.feats.length, pad = 28;
  const cx = i => pad + i / Math.max(1, n-1) * (cc.width - 2*pad);
  const cy = v => cc.height - 18 - (v / 100) * (cc.height - 32);
  cg.strokeStyle = 'rgba(255,255,255,0.08)'; cg.lineWidth = 1;
  for (const v of [25, 50, 75]) { cg.beginPath(); cg.moveTo(pad, cy(v)); cg.lineTo(cc.width-pad, cy(v)); cg.stroke(); }
  // Goal vertical marker
  cg.strokeStyle = 'rgba(239,68,68,0.5)'; cg.setLineDash([4,3]);
  cg.beginPath(); cg.moveTo(cx(g.goal_k), 10); cg.lineTo(cx(g.goal_k), cc.height-14); cg.stroke(); cg.setLineDash([]);
  // P(Open) curve
  cg.strokeStyle = '#10b981'; cg.lineWidth = 2.5; cg.beginPath();
  g.feats.forEach((x,i) => i===0 ? cg.moveTo(cx(i), cy(x.p_open)) : cg.lineTo(cx(i), cy(x.p_open))); cg.stroke();
  // Deception index curve
  cg.strokeStyle = '#f59e0b'; cg.lineWidth = 1.8; cg.beginPath();
  g.feats.forEach((x,i) => i===0 ? cg.moveTo(cx(i), cy(x.decep_idx)) : cg.lineTo(cx(i), cy(x.decep_idx))); cg.stroke();
  // Current playhead
  cg.strokeStyle = '#f8fafc'; cg.lineWidth = 1.5;
  cg.beginPath(); cg.moveTo(cx(fi), 8); cg.lineTo(cx(fi), cc.height-14); cg.stroke();
}

document.getElementById('playBtn').onclick = () => { playing = !playing; document.getElementById('playBtn').textContent = playing ? 'Pause' : 'Play'; };
scrub.oninput = e => { fi = +e.target.value; draw(); };
function loop(ts) {
  if (playing && ts - lastTs > 110) { lastTs = ts; fi = (fi + 1) % GOALS[gi].frames.length; draw(); }
  requestAnimationFrame(loop);
}
buildWeights();
selectGoal(0);
requestAnimationFrame(loop);
</script></body></html>
"""

if __name__ == "__main__":
    main()
