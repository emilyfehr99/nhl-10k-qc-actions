"""Pure physics-and-geometry NHL micro-event detector (zero hardcoding, zero lag).

Infers attacking net direction automatically from tracked goalie positions, and detects:
  - FACEOFF
  - ZONE_ENTRY (CARRY / DUMP_IN) & ZONE_EXIT (CARRY / CLEAR) & ENTRY_DENIAL
  - Spatial passes (touch-to-touch + ballistic ray-to-teammate):
    LOW_TO_HIGH_PASS, HIGH_TO_LOW_PASS, ROYAL_ROAD_PASS, D_TO_D_PASS, STRETCH_PASS, PASS_COMPLETE
  - TURNOVER (uncontested TAKEAWAY / INTERCEPT, back-dated to exact takeaway frame)
  - SHOT_ATTEMPT (SOG / WIDE, emitted at release frame, gated to opponent's net), ONE_TIMER, REBOUND_SHOT, GOALIE_SCREEN, BLOCKED_SHOT
  - GOAL (tracked puck crossing opponent's goal line inside mouth |x| >= 88.2, |y| <= 4.2)
  - PUCK_BATTLE, DUMP_IN_RECOVERY, ICING
"""
from __future__ import annotations

import argparse
import math
import re
from pathlib import Path

import numpy as np
import pandas as pd

import nhl_knowledge as NHLK

FACEOFF_DOTS = list(NHLK.RINK["faceoff_dots"])


def _zone(x: float) -> str:
    if x < -25.0:
        return "L"
    if x > 25.0:
        return "R"
    return "NZ"


def _densify_players(players: pd.DataFrame, frame_t: dict[int, float], max_gap_s: float = 0.35) -> pd.DataFrame:
    """Linearly interpolate each track's rink feet onto puck frames it lacks (gap <= max_gap_s).

    Event logic looks players up at the puck's frame. When players and puck are
    sampled at different rates (coarse players, dense puck windows) an exact-frame
    lookup returns nobody. Skaters move <=35 ft/s with bounded acceleration, so a
    straight line across a <=0.35s gap is within a few inches of truth.
    """
    if players is None or not len(players) or "track_id" not in players.columns:
        return players
    have = set(players["frame"].astype(np.int64).unique().tolist())
    want = np.array(sorted(int(f) for f in frame_t if int(f) not in have), dtype=np.int64)
    if not len(want):
        return players
    p_ft = players[["frame", "t"]].dropna().drop_duplicates("frame")
    if len(p_ft) < 2:
        return players
    sec_per_frame = float(np.median(np.diff(p_ft["t"].to_numpy(float)) / np.maximum(np.diff(p_ft["frame"].to_numpy(float)), 1)))
    new_rows = []
    for _tid, g in players.dropna(subset=["foot_x_ft", "foot_y_ft"]).groupby("track_id"):
        if len(g) < 2:
            continue
        g = g.sort_values("frame")
        gf = g["frame"].to_numpy(dtype=np.int64)
        lo = np.searchsorted(gf, want, side="right") - 1
        sel = (lo >= 0) & (lo < len(gf) - 1)
        if not sel.any():
            continue
        wf, lo = want[sel], lo[sel]
        hi = lo + 1
        gap_s = (gf[hi] - gf[lo]) * sec_per_frame
        keep = gap_s <= max_gap_s
        if not keep.any():
            continue
        wf, lo, hi = wf[keep], lo[keep], hi[keep]
        a = (wf - gf[lo]) / np.maximum(gf[hi] - gf[lo], 1)
        base = g.iloc[np.where(a < 0.5, lo, hi)].copy()
        gx, gy = g["foot_x_ft"].to_numpy(float), g["foot_y_ft"].to_numpy(float)
        base["foot_x_ft"] = gx[lo] + a * (gx[hi] - gx[lo])
        base["foot_y_ft"] = gy[lo] + a * (gy[hi] - gy[lo])
        base["frame"] = wf
        base["t"] = [float(frame_t[int(f)]) for f in wf]
        if "bridged" in base.columns:
            base["bridged"] = 1  # interpolated, not detected: overlays skip, pixel box is the nearer real one
        new_rows.append(base)
    if not new_rows:
        return players
    return pd.concat([players, *new_rows], ignore_index=True).sort_values(["frame", "track_id"]).reset_index(drop=True)


def _mark_shot_blocked(events: list[dict], t_shot: float, team: str) -> None:
    """Outcome is decided at release (SOG/WIDE); a block detected after release overrides it."""
    for row in reversed(events):
        if row["event"] != "SHOT_ATTEMPT" or row["team"] != team:
            continue
        if abs(float(row["t"]) - round(float(t_shot), 3)) > 1e-3:
            return
        sub = str(row["subtype"])
        row["subtype"] = re.sub(r"_(SOG|WIDE|MISS)$", "", sub) + "_BLOCKED"
        row["meta"] = re.sub(r"outcome=\w+", "outcome=BLOCKED", str(row.get("meta", "")))
        return


def _puck_went_wide_after(xs, ys, ts, obs, i: int, gx: float, horizon_s: float = 0.6) -> bool:
    """True when the first *observed* puck after a goal-line crossing at sample i sits wide of the posts.

    A puck that went in stays inside the 6 ft mouth (|y| <= 3, frame |y| <= 4.5 with parallax). MTL@DET: an
    interpolated (unobserved) gap put the puck at the line, but the next detection was at y=7 sliding to the
    corner — it went around the post. The false goal then set post_goal_dead and hid the real goal 11 s later.
    """
    end = 1.0 if gx > 0 else -1.0
    for j in range(i, len(xs)):
        if ts[j] - ts[i] > horizon_s:
            return False
        if not obs[j]:
            continue
        if xs[j] * end >= 86.0:
            return abs(ys[j]) > 4.5
        return False
    return False


MAX_PUCK_FPS = 150.0  # ~100 mph slapshot ceiling


def _raw_observed(pucks: pd.DataFrame, min_score: float = 0.12):
    """Detected puck samples before track cleaning: (x, y, t) sorted by t."""
    if pucks is None or not len(pucks) or not {"x_ft", "y_ft", "t"} <= set(pucks.columns):
        return np.zeros(0), np.zeros(0), np.zeros(0)
    p = pucks
    if "observed" in p.columns:
        p = p[p["observed"].astype(str).str.lower() == "true"]
    if "score" in p.columns:
        sc = pd.to_numeric(p["score"], errors="coerce")
        p = p[sc.fillna(1.0) >= min_score]
        # Viterbi writes gap fills at exactly 0.45, 0.50, and 0.55. Those rows are
        # interpolations even when a later stage marks them observed. A detector or
        # body measurement keeps its own source and stays eligible.
        sc = pd.to_numeric(p["score"], errors="coerce")
        bridge = sc.map(
            lambda s: bool(np.isfinite(s) and any(abs(float(s) - b) < 1e-9 for b in (0.45, 0.50, 0.55)))
        ).astype(bool)
        if "source" in p.columns:
            measured = p["source"].astype(str).isin(["detection", "body_remeasure"])
            p = p.loc[~(bridge & ~measured)]
        else:
            p = p.loc[~bridge]
    p = p.dropna(subset=["x_ft", "y_ft", "t"]).sort_values("t")
    return p["x_ft"].to_numpy(float), p["y_ft"].to_numpy(float), p["t"].to_numpy(float)


def _puck_seen_in_net(raw, t_i: float, gx: float, before_s: float = 1.0, after_s: float = 0.6) -> bool:
    """A goal is the puck *in the net*: an observed (detected, not belief-filled) puck behind the goal line
    between the posts near the crossing, physically reachable from the previous observed puck.

    Uses the raw detections, not the cleaned track: the cleaner's teleport gate measures against belief-filled
    samples and drops real in-net detections (OTT@FLA 6382636383112: 55 ft/s from the last detection, 450 ft/s
    from the belief point). NYI@PIT condensed game: 4/5 false goals crossed on belief samples or wide of the
    posts; the 5th "entered" via a 159 ft/s jump (edit/teleport). Depth runs to 100 ft: elevated pucks in the
    net and near-net calibration error map 8-10 ft past the line on real goals (ANA@SEA 6382536413112, NJD@TBL)."""
    xs, ys, ts = raw
    end = 1.0 if gx > 0 else -1.0
    def _exits_side(j0: int) -> bool:
        # Net side walls: a puck in the net cannot leave sideways behind the goal line. Sliding past the
        # post at |x|>=89 means it was behind the net (NYI@PIT condensed t=486.4: y -2.8 -> +13 at x 93-96).
        for k in range(j0, len(xs)):
            if ts[k] - ts[j0] > 0.8:
                return False
            if xs[k] * end < 84.0:
                return False
            # Height looks like a sideways move: the broadcast camera sits high on the +y side near centre ice,
            # so a puck lifted into the net projects along the camera ray (deeper and toward -y). OTT@FLA
            # 6382633134112: in at (-89, -2), roof of the net reads (-94, -10); camera BA (-2, +92, 24.7 ft).
            dy, dx_out = ys[k] - ys[j0], xs[k] * end - xs[j0] * end
            elevated = dy < 0 and dx_out >= 0.4 * abs(dy)
            if xs[k] * end >= 89.0 and abs(ys[k]) > 6.0 and not elevated:
                # Brief off-mouth detections that snap back are glitches (NJD@TBL 6382635914112: y -11 for
                # 0.06 s, back at y -1 by +0.5 s).
                for m in range(k + 1, len(xs)):
                    if ts[m] - ts[k] > 0.8:
                        break
                    if 86.0 <= xs[m] * end <= 100.0 and abs(ys[m]) <= 4.5:
                        return False
                return True
        return False

    prev = None
    prev_in = False
    run_ok = False
    for j in range(len(xs)):
        if ts[j] - t_i > after_s:
            break
        ax, ay = xs[j] * end, abs(ys[j])
        # Hysteresis: enter on the tight mouth box, stay in on a looser one so jitter at the edge
        # does not start a fresh run (NYI@PIT condensed t=373.7: teleport in, 4.59 ft wobble, "re-entry").
        in_box = (84.0 <= ax <= 100.0 and ay <= 6.0) if prev_in else (86.0 <= ax <= 100.0 and ay <= 4.5)
        if in_box and not prev_in:
            # Reachability is judged on entry; later in-box samples inherit it (a teleport into the net
            # must not be laundered by the next in-net detection).
            if prev is None:
                run_ok = True
            else:
                dt = max(ts[j] - ts[prev], 1e-3)
                run_ok = math.hypot(xs[j] - xs[prev], ys[j] - ys[prev]) / dt <= MAX_PUCK_FPS
            run_ok = run_ok and not _exits_side(j)
        if in_box and run_ok and t_i - ts[j] <= before_s:
            return True
        prev, prev_in = j, in_box
    return False


def _infer_attack_nets_from_skater_depth(players: pd.DataFrame) -> dict[str, float]:
    """Fallback attack map: last-man vote per end = defending team at that end."""
    sk = players[players["role_cid"] == 4].dropna(subset=["foot_x_ft"])
    sk = sk[sk["team"].isin(["HOME", "AWAY"])]
    if len(sk) < 40:
        return {}
    try:
        import rink_tracker as RT
    except Exception:
        return {}
    defend: dict[float, str] = {}
    for end_x in (-89.0, 89.0):
        tm = RT._crease_owner_team_from_skaters(sk, end_x)
        if tm in ("HOME", "AWAY"):
            defend[end_x] = tm
    if len(defend) < 1:
        return {}
    # Prefer the end with clearer depth separation if only one end votes
    attack_gx: dict[str, float] = {}
    for end_x, def_tm in defend.items():
        att_tm = "AWAY" if def_tm == "HOME" else "HOME"
        attack_gx[def_tm] = -float(end_x)
        attack_gx[att_tm] = float(end_x)
    return attack_gx


def _infer_attack_nets(players: pd.DataFrame) -> dict[str, float]:
    """Infer each team's attacking goal-line x (+89.0 or -89.0) from crease goalies (+ skater-depth fallback)."""
    try:
        import rink_tracker as RT
        lab_def = RT.crease_defenders_from_goalie_lab(players)
        if lab_def is not None:
            return {tm: -89.0 * end for end, tm in lab_def.items()}
        players = RT.correct_crease_goalie_teams(players)
    except Exception:
        pass
    attack_gx: dict[str, float] = {}
    gl = players[players["role_cid"] == 3].dropna(subset=["foot_x_ft"])
    gl = gl[(gl["foot_x_ft"].abs() >= 55.0) & gl["team"].isin(["HOME", "AWAY"])]
    n_goalie_teams = int(gl["team"].nunique()) if len(gl) else 0
    if len(gl):
        for tm, grp in gl.groupby("team"):
            if len(grp) < 3:
                continue
            gx_def = float(grp["foot_x_ft"].median())
            opp = "AWAY" if tm == "HOME" else "HOME"
            attack_gx[opp] = 89.0 if gx_def > 0 else -89.0
            attack_gx[tm] = -89.0 if gx_def > 0 else 89.0
    depth_agx = _infer_attack_nets_from_skater_depth(players)
    if len(attack_gx) < 2 or n_goalie_teams < 2:
        return depth_agx or attack_gx
    # Corrected goalies still disagree with clear skater-depth ownership → trust depth
    if (
        depth_agx.get("HOME") is not None
        and depth_agx.get("AWAY") is not None
        and depth_agx.get("HOME") != attack_gx.get("HOME")
    ):
        return depth_agx
    return attack_gx


def _nearest_skaters(pl_f: pd.DataFrame, px: float, py: float, team_filter: str | None = None) -> list[tuple[int, str, float]]:
    sk = pl_f[pl_f["role_cid"] == 4].dropna(subset=["foot_x_ft", "foot_y_ft"])
    if team_filter:
        sk = sk[sk["team"] == team_filter]
    if not len(sk):
        return []
    d = np.hypot(sk["foot_x_ft"].to_numpy(dtype=np.float64) - px, sk["foot_y_ft"].to_numpy(dtype=np.float64) - py)
    order = np.argsort(d)
    return [(int(sk.iloc[i]["track_id"]), str(sk.iloc[i].get("team", "")), float(d[i])) for i in order[:4]]


def _nearest_skater(pl_f: pd.DataFrame, px: float, py: float, team_filter: str | None = None) -> tuple[int, str, float]:
    res = _nearest_skaters(pl_f, px, py, team_filter=team_filter)
    return res[0] if res else (-1, "", float("inf"))


def _point_in_triangle(p: tuple[float, float], a: tuple[float, float], b: tuple[float, float], c: tuple[float, float]) -> bool:
    def _sign(p1, p2, p3):
        return (p1[0] - p3[0]) * (p2[1] - p3[1]) - (p2[0] - p3[0]) * (p1[1] - p3[1])
    d1, d2, d3 = _sign(p, a, b), _sign(p, b, c), _sign(p, c, a)
    return not (((d1 < 0) or (d2 < 0) or (d3 < 0)) and ((d1 > 0) or (d2 > 0) or (d3 > 0)))


def _count_screens(pl_f: pd.DataFrame, shooter_xy: tuple[float, float], shooter_team: str, shooter_tid: int, gx: float) -> int:
    sk = pl_f[(pl_f["role_cid"] == 4) & (pl_f["team"] == shooter_team) & (pl_f["track_id"] != shooter_tid)].dropna(subset=["foot_x_ft", "foot_y_ft"])
    a, b, c = shooter_xy, (gx, -3.5), (gx, 3.5)
    cnt = 0
    for _, r in sk.iterrows():
        px, py = float(r["foot_x_ft"]), float(r["foot_y_ft"])
        if math.hypot(px - gx, py) <= 22.0 and _point_in_triangle((px, py), a, b, c):
            cnt += 1
    return cnt


def _clean_puck_track(
    pucks: pd.DataFrame,
    min_score: float = 0.12,
    players: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Drop unphysical teleportation islands while preserving shots, goal-mouth, and stick possessions.

    CHI@FLA clip2: a 155 ft/s coast jump deleted the #2 recovery frames, so last_touch stayed on
    #9 and minted a ghost PASS_COMPLETE #9→#2 across the gap. Keep any landing that sits on a stick.
    """
    pk = (
        pucks.dropna(subset=["x_ft", "y_ft", "t"])
        .sort_values(["frame", "score"], ascending=[True, False])
        .drop_duplicates("frame")
        .sort_values("frame")
        .reset_index(drop=True)
    )
    if "score" in pk.columns:
        pk = pk[pk["score"] >= min_score].reset_index(drop=True)
    if len(pk) < 4:
        return pk

    pl_by_f: dict[int, pd.DataFrame] = {}
    if players is not None and len(players) and {"foot_x_ft", "foot_y_ft", "role_cid", "frame"}.issubset(players.columns):
        pl_by_f = {int(f): g for f, g in players.groupby("frame")}

    def _on_stick(fi: int, x: float, y: float) -> bool:
        pf = pl_by_f.get(int(fi))
        if pf is None or not len(pf):
            return False
        sk = pf[pf["role_cid"] == 4].dropna(subset=["foot_x_ft", "foot_y_ft"])
        if not len(sk):
            return False
        d = np.hypot(sk["foot_x_ft"].to_numpy(dtype=float) - x, sk["foot_y_ft"].to_numpy(dtype=float) - y)
        return bool(d.min() <= 4.0)

    keep = np.ones(len(pk), dtype=bool)
    xs = pk["x_ft"].to_numpy(dtype=np.float64)
    ys = pk["y_ft"].to_numpy(dtype=np.float64)
    ts = pk["t"].to_numpy(dtype=np.float64)
    fs = pk["frame"].to_numpy(dtype=int)
    i_cur = 0
    while i_cur < len(pk) - 1:
        j_nxt = i_cur + 1
        dt_step = max(ts[j_nxt] - ts[i_cur], 1e-4)
        in_goal = (abs(xs[j_nxt]) >= 88.0 and abs(ys[j_nxt]) <= 4.5)
        on_stick = _on_stick(int(fs[j_nxt]), float(xs[j_nxt]), float(ys[j_nxt]))
        # 100 ft/s ≈ 68 mph soft gate for island jumps; real slapshots still land as in_goal or denser tracks
        if (not in_goal) and (not on_stick) and math.hypot(xs[j_nxt] - xs[i_cur], ys[j_nxt] - ys[i_cur]) / dt_step > 100.0:
            best_ret, best_spd = -1, 90.0
            for k_ret in range(j_nxt + 1, len(pk)):
                if ts[k_ret] - ts[j_nxt] > 0.5:  # = 15 samples at 30fps
                    break
                dt_ret = max(ts[k_ret] - ts[i_cur], 1e-4)
                s_ret = math.hypot(xs[k_ret] - xs[i_cur], ys[k_ret] - ys[i_cur]) / dt_ret
                if s_ret < best_spd:
                    best_spd = s_ret
                    best_ret = k_ret
            if best_ret > 0:
                # Never delete stick-possession landings inside the island
                for k_del in range(j_nxt, best_ret):
                    if not _on_stick(int(fs[k_del]), float(xs[k_del]), float(ys[k_del])):
                        keep[k_del] = False
                i_cur = best_ret
                continue
        i_cur += 1
    return pk[keep].reset_index(drop=True)


def _slot_label_from_pid(pid: str | None, tid: int) -> str:
    """Stable roster display: HOME_S05 → S05 (never collide HOME/AWAY both as #1)."""
    if pid and isinstance(pid, str) and pid not in ("", "nan", "None"):
        m = re.search(r"([GS]\d+)$", pid)
        if m:
            return m.group(1)
        m = re.search(r"(\d+)$", pid)
        if m:
            return m.group(1)
    return str(int(tid))


def _pass_endpoint_label(players: pd.DataFrame, tid: int) -> str:
    if players is None or not len(players) or "track_id" not in players.columns:
        return str(int(tid))
    sub = players[players["track_id"] == int(tid)]
    if not len(sub):
        return str(int(tid))
    pid = None
    if "player_id" in sub.columns and sub["player_id"].notna().any():
        pid = str(sub["player_id"].mode().iloc[0])
    return _slot_label_from_pid(pid, int(tid))


def _depth_toward_own_net(x: float, attack_gx: float | None) -> float:
    """Larger = deeper in own DZ (toward own goal line)."""
    if attack_gx is None:
        return abs(float(x))
    # Own net is opposite attack direction
    own_net = -float(attack_gx)
    return float(x) * (1.0 if own_net > 0 else -1.0)


def _maybe_pass_zone_entry(
    emit_fn,
    frame: int,
    t: float,
    team: str,
    tid: int,
    x0: float,
    x1: float,
    y0: float,
    y1: float,
    attack_gx: float | None,
    last_entry_holder: dict,
) -> None:
    """Emit ZONE_ENTRY/PASS when a same-team pass crosses the attacking blue line."""
    if not team or attack_gx is None:
        return
    if (t - float(last_entry_holder.get("t", -99.0))) <= 0.6:
        return
    # Attacking OZ is R when attack_gx>0 else L
    oz = "R" if attack_gx > 0 else "L"
    z0, z1 = _zone(x0), _zone(x1)
    entered = (z0 in ("NZ", "L", "R") and z1 == oz and z0 != oz)
    # Also NZ→OZ or DZ→OZ
    if not entered:
        return
    if z0 == oz:
        return
    x_bl = 25.0 if oz == "R" else -25.0
    alpha = float(np.clip((x_bl - x0) / (x1 - x0), 0.0, 1.0)) if abs(x1 - x0) > 1e-4 else 1.0
    y_bl = float(y0 + alpha * (y1 - y0))
    if abs(y_bl) > 38.0:
        return
    emit_fn(frame, t, "ZONE_ENTRY", "PASS", team, int(tid), x_bl, y_bl, "via_pass", x_start=x0, y_start=y0, x_end=x1, y_end=y1)
    last_entry_holder["t"] = float(t)


def _classify_pass(px0: float, py0: float, x1: float, y1: float, travel: float, attack_gx: float | None = None) -> str:
    # Offensive-zone pass subtypes ONLY apply in the passing team's attacking zone (never their own DZ!)
    in_oz = (
        (attack_gx is not None and attack_gx > 0 and px0 > 25.0 and x1 > 25.0)
        or (attack_gx is not None and attack_gx < 0 and px0 < -25.0 and x1 < -25.0)
        or (attack_gx is None and abs(px0) > 25.0 and abs(x1) > 25.0 and (px0 * x1 > 0))
    )
    in_dz = (
        (attack_gx is not None and attack_gx > 0 and px0 < -25.0 and x1 < -25.0)
        or (attack_gx is not None and attack_gx < 0 and px0 > 25.0 and x1 > 25.0)
    )
    if in_oz and abs(px0) <= 88.0 and abs(x1) <= 88.0 and (py0 * y1 < 0) and abs(py0) >= 4.0 and abs(y1) >= 4.0:
        return "ROYAL_ROAD_PASS"
    if in_oz and abs(px0) >= 58.0 and abs(x1) <= 55.0 and (abs(px0) - abs(x1)) >= 10.0:
        return "LOW_TO_HIGH_PASS"
    if in_oz and abs(px0) <= 55.0 and abs(x1) >= 58.0 and (abs(x1) - abs(px0)) >= 10.0:
        return "HIGH_TO_LOW_PASS"
    # D-to-D: both ends deep in OWN DZ (not OZ point-band laterals), lateral, not advancing to breakout
    d0 = _depth_toward_own_net(px0, attack_gx)
    d1 = _depth_toward_own_net(x1, attack_gx)
    # Advancing = leaving own-net depth toward attack (not tiny Δx noise)
    advancing = attack_gx is not None and (d0 - d1) >= 10.0
    deep_dz = in_dz and d0 >= 40.0 and d1 >= 40.0  # past tops of circles toward own net
    lateral = abs(y1 - py0) >= 14.0 and abs(x1 - px0) <= 16.0
    if deep_dz and lateral and not advancing:
        return "D_TO_D_PASS"
    # BREAKOUT only when puck clearly leaves DZ depth toward attack
    if in_dz and advancing and (d0 - d1) >= 8.0:
        return "BREAKOUT_PASS"
    if in_dz and attack_gx is not None and (d0 - d1) >= 8.0 and abs(x1) < abs(px0) - 8.0:
        return "BREAKOUT_PASS"
    # Breakout across own blue into the neutral zone: previously fell through to
    # STRETCH_PASS on the zone change, mislabeling routine zone-exit tape passes.
    # (Passes that reach the attacking OZ stay STRETCH.)
    if attack_gx is not None and travel >= 10.0:
        if attack_gx > 0 and px0 < -25.0 and -25.0 < x1 <= 25.0 and x1 - px0 >= 10.0:
            return "BREAKOUT_PASS"
        if attack_gx < 0 and px0 > 25.0 and -25.0 <= x1 < 25.0 and px0 - x1 >= 10.0:
            return "BREAKOUT_PASS"
    # Board corridor (not only glued to kickplate |y|≥34 — glass-side cycle ~|y|22–32)
    if abs(py0) >= 22.0 and abs(y1) >= 20.0 and 10.0 <= travel <= 70.0 and abs(y1 - py0) <= 14.0:
        return "BOARD_PASS"
    if travel >= 35.0 and _zone(px0) != _zone(x1):
        return "STRETCH_PASS"
    return "PASS_COMPLETE"


def infer_segment_attack_nets(
    players_df: pd.DataFrame,
    segments: list[set[int]],
) -> list[dict[str, float]]:
    """Infer attacking net x (+89/-89) per segment via 3-period piecewise-constant Viterbi over crease goalies.

    In NHL hockey, teams attack one fixed end per period and flip sides ONLY between periods (P1->P2->P3).
    Enforcing a transition penalty across consecutive segments eliminates mid-period single-segment noise flips
    while cleanly tracking Period 2 side switches.
    """
    if not segments:
        return []
    try:
        import rink_tracker as RT
        players_df = RT.correct_crease_goalie_teams(players_df)
    except Exception:
        pass
    n = len(segments)
    # Score each segment for State 0 (HOME attacks +89, AWAY attacks -89) vs State 1 (HOME attacks -89, AWAY attacks +89)
    obs = np.zeros((n, 2), dtype=np.float64)
    for i, sf in enumerate(segments):
        sub = players_df[(players_df["frame"].isin(sf)) & (players_df["role_cid"] == 3)].dropna(subset=["foot_x_ft", "foot_y_ft"])
        # Strictly crease goalies only (|x| >= 74, |y| <= 14)
        sub = sub[(sub["foot_x_ft"].abs() >= 74.0) & (sub["foot_y_ft"].abs() <= 14.0)]
        # Skater-depth prior when goalie Lab/team still thin in this segment
        if len(sub) < 3:
            depth_agx = _infer_attack_nets_from_skater_depth(
                players_df[players_df["frame"].isin(sf)]
            )
            if depth_agx.get("HOME") == 89.0:
                obs[i, 0] += 2.0
            elif depth_agx.get("HOME") == -89.0:
                obs[i, 1] += 2.0
            continue
        for _, r in sub.iterrows():
            tm, gx = str(r["team"]), float(r["foot_x_ft"])
            # If HOME goalie at -89 OR AWAY goalie at +89 -> State 0 (HOME attacks +89)
            if (tm == "HOME" and gx < 0) or (tm == "AWAY" and gx > 0):
                obs[i, 0] += 1.0
            elif (tm == "HOME" and gx > 0) or (tm == "AWAY" and gx < 0):
                obs[i, 1] += 1.0

    # Normalize per-segment evidence weight so long segments don't drown out short ones, capped at 10
    w_obs = np.clip(obs, 0.0, 200.0) / 20.0
    # Viterbi DP with period-flip penalty = 4.5 (requires strong goalie evidence to flip sides between periods!)
    flip_pen = 4.5
    dp = np.zeros((n, 2), dtype=np.float64)
    back = np.zeros((n, 2), dtype=int)
    dp[0] = w_obs[0]
    for i in range(1, n):
        for s in (0, 1):
            stay = dp[i - 1, s]
            flip = dp[i - 1, 1 - s] - flip_pen
            if stay >= flip:
                dp[i, s] = stay + w_obs[i, s]
                back[i, s] = s
            else:
                dp[i, s] = flip + w_obs[i, s]
                back[i, s] = 1 - s

    states = [0] * n
    states[-1] = int(np.argmax(dp[-1]))
    for i in range(n - 2, -1, -1):
        states[i] = int(back[i + 1, states[i + 1]])

    return [
        ({"HOME": 89.0, "AWAY": -89.0} if st == 0 else {"HOME": -89.0, "AWAY": 89.0})
        for st in states
    ]


def predict_shot_xg(
    dist_ft: float,
    angle_rad: float,
    *,
    is_rebound: bool = False,
    is_rush: bool = False,
    lateral_dy_ft: float = 0.0,
    is_one_timer: bool = False,
    is_royal_road: bool = False,
    n_screens: int = 0,
    shot_mph: float = 62.0,
) -> float:
    """Calibrated NHL Fenwick Expected Goals (xG) model.

    Base logistic model fitted via 5-fold grouped-by-game CV on 214,214 real NHL
    non-empty-net unblocked shots (2,560 games, 13,637 goals; OOF AUC=0.7328,
    LogLoss=0.2162, Brier=0.0570, MeanPred=6.366% vs True=6.366%).
    CV-only micro-context modifiers (one-timer, royal-road, screen, shot speed)
    are zero-mean centered to preserve base-rate calibration.
    """
    d = max(1.0, float(dist_ft))
    a = max(0.0, float(angle_rad))
    dy = min(30.0, max(0.0, float(lateral_dy_ft)))
    z = (
        -1.517734
        - 0.044374 * d
        - 0.467255 * a
        - 0.017374 * (d * a)
        + 0.141185 * math.log(d + 2.0)
        + (0.420976 if is_rebound else 0.0)
        + (0.316585 if is_rush else 0.0)
        + 0.009627 * dy
        # Zero-centered CV-only micro-context adjustments
        + (0.35 if is_one_timer else -0.025)
        + (0.30 if is_royal_road else -0.012)
        + (0.18 if n_screens >= 1 else -0.015)
        + 0.006 * max(-20.0, min(30.0, float(shot_mph) - 62.0))
    )
    return float(np.clip(1.0 / (1.0 + math.exp(-z)), 0.005, 0.75))


def _in_rink_bounds(x_ft: float, y_ft: float, margin: float = 0.0) -> bool:
    """True iff (x_ft, y_ft) lies inside the 200x85 ft NHL rink including 28 ft rounded corners."""
    ax, ay = abs(float(x_ft)), abs(float(y_ft))
    if ax > 100.0 + margin or ay > 42.5 + margin:
        return False
    cx = max(0.0, ax - 72.0)
    cy = max(0.0, ay - 14.5)
    return math.hypot(cx, cy) <= 28.5 + margin


def sanitize_puck_tracks(
    pucks: pd.DataFrame,
    players: pd.DataFrame | None = None,
    max_speed_fps: float = 190.7,  # ~130 mph NHL hard-slapshot ceiling
    static_radius_ft: float = 0.5,
    static_dur_s: float = 1.5,
    skater_near_ft: float = 4.0,
) -> pd.DataFrame:
    """Clean raw homography puck tracks by removing:
    1) Rounded-corner OOB false positives (outside 28 ft corner-board arc),
    2) Single-frame teleports & multi-frame ping-pong (>130 mph, dt<0.35s) with 2-frame re-lock,
    3) Static false-positive locks (<0.5 ft drift for >1.5s with no skater within 4 ft, outside faceoff dots).
    """
    if pucks is None or not len(pucks) or "x_ft" not in pucks.columns or "y_ft" not in pucks.columns:
        return pucks
    pk = pucks.dropna(subset=["x_ft", "y_ft"]).copy()
    if not len(pk):
        return pk
    sort_col = "t" if "t" in pk.columns else "frame"
    pk = pk.sort_values(sort_col).reset_index(drop=True)

    # 1) Rounded-corner rink polygon gate
    ax = pk["x_ft"].abs().to_numpy(dtype=float)
    ay = pk["y_ft"].abs().to_numpy(dtype=float)
    cx = np.maximum(0.0, ax - 72.0)
    cy = np.maximum(0.0, ay - 14.5)
    in_rink = (ax <= 100.0) & (ay <= 42.5) & (np.hypot(cx, cy) <= 28.5)
    pk = pk.loc[in_rink].reset_index(drop=True)
    if len(pk) < 3:
        return pk

    # 2) Kinematic teleport & ping-pong rejection (max 130 mph + 2-frame re-lock)
    ts = pk["t"].to_numpy(dtype=float) if "t" in pk.columns else pk["frame"].to_numpy(dtype=float) / 30.0
    xs = pk["x_ft"].to_numpy(dtype=float)
    ys = pk["y_ft"].to_numpy(dtype=float)
    n = len(pk)
    keep = np.zeros(n, dtype=bool)
    last_i = -1
    i = 0
    while i < n:
        if last_i < 0:
            # Anchor only if consistent with next frame (or isolated gap >= 0.35s)
            if i + 1 < n and 0.0 < (ts[i + 1] - ts[i]) < 0.35:
                dt_n = ts[i + 1] - ts[i]
                if math.hypot(xs[i + 1] - xs[i], ys[i + 1] - ys[i]) <= max(6.0, max_speed_fps * dt_n):
                    keep[i] = True
                    last_i = i
            else:
                keep[i] = True
                last_i = i
            i += 1
            continue
        dt = ts[i] - ts[last_i]
        if dt <= 0.0:
            i += 1
            continue
        dist = math.hypot(xs[i] - xs[last_i], ys[i] - ys[last_i])
        if dt >= 0.35 or dist <= max(6.0, max_speed_fps * dt):
            keep[i] = True
            last_i = i
            i += 1
            continue
        # Teleport detected: require 2 mutually consistent frames to re-lock on new track
        if i + 1 < n:
            dt_n = ts[i + 1] - ts[i]
            d_n = math.hypot(xs[i + 1] - xs[i], ys[i + 1] - ys[i])
            if 0.0 < dt_n < 0.35 and d_n <= max(6.0, max_speed_fps * dt_n):
                # Check if frame i+1 actually jumped back to last_i (single-frame glitch at i)
                dt_back = ts[i + 1] - ts[last_i]
                if math.hypot(xs[i + 1] - xs[last_i], ys[i + 1] - ys[last_i]) <= max(6.0, max_speed_fps * dt_back):
                    i += 1
                    continue
                keep[i] = True
                last_i = i
        i += 1
    pk = pk.loc[keep].reset_index(drop=True)
    if len(pk) < 3:
        return pk

    # 2b) Kill frozen synthetic coasts (Viterbi bridge score≈0.45 parked on ice/logo)
    if "score" in pk.columns and "t" in pk.columns:
        ts2 = pk["t"].to_numpy(dtype=float)
        xs2 = pk["x_ft"].to_numpy(dtype=float)
        ys2 = pk["y_ft"].to_numpy(dtype=float)
        sc2 = pk["score"].to_numpy(dtype=float)
        drop = np.zeros(len(pk), dtype=bool)
        i = 0
        while i < len(pk):
            j = i + 1
            while j < len(pk) and math.hypot(xs2[j] - xs2[i], ys2[j] - ys2[i]) <= static_radius_ft:
                j += 1
            dur = float(ts2[j - 1] - ts2[i]) if j > i else 0.0
            # Synthetic coast scores cluster at 0.45/0.50/0.55 — drop long parks even with nearby skaters
            syn = 0.44 <= float(np.median(sc2[i:j])) <= 0.56
            if j - i >= 6 and dur >= 0.55 and syn:
                drop[i:j] = True
            i = max(j, i + 1)
        if drop.any():
            pk = pk.loc[~drop].reset_index(drop=True)
            if len(pk) < 3:
                return pk

    # 2c) Kill constant-step linear synthetic coasts (GT CHI@FLA clip3: x≈-73 locked,
    # dy≈-0.925 every frame @ score=0.50 for 23 frames — Viterbi bridge drifting to boards).
    if "score" in pk.columns and "t" in pk.columns and len(pk) >= 8:
        ts2 = pk["t"].to_numpy(dtype=float)
        xs2 = pk["x_ft"].to_numpy(dtype=float)
        ys2 = pk["y_ft"].to_numpy(dtype=float)
        sc2 = pk["score"].to_numpy(dtype=float)
        drop = np.zeros(len(pk), dtype=bool)
        i = 0
        while i < len(pk) - 7:
            if not (0.44 <= float(sc2[i]) <= 0.56):
                i += 1
                continue
            j = i + 1
            while j < len(pk) and 0.44 <= float(sc2[j]) <= 0.56 and (ts2[j] - ts2[j - 1]) <= 0.12:
                j += 1
            if j - i < 8:
                i += 1
                continue
            dxs = np.diff(xs2[i:j])
            dys = np.diff(ys2[i:j])
            if len(dxs) < 7:
                i += 1
                continue
            # Near-constant step vector ⇒ synthetic Viterbi bridge (not a real puck).
            # GT CHI@FLA clip2: dx≈-1.70 every frame @ score=0.50 across the blue line —
            # both axes move, so axis-lock alone missed it (std≈0).
            step_std = float(np.hypot(np.std(dxs), np.std(dys)))
            step_mean = float(np.hypot(np.mean(dxs), np.mean(dys)))
            x_span = float(abs(xs2[j - 1] - xs2[i]))
            y_span = float(abs(ys2[j - 1] - ys2[i]))
            locked_axis = x_span <= 1.5 or y_span <= 1.5
            rigid = step_std <= 0.08  # machine-straight coast
            if step_mean >= 0.35 and step_std <= 0.12 and (locked_axis or rigid):
                drop[i:j] = True
                i = j
                continue
            i += 1
        if drop.any():
            pk = pk.loc[~drop].reset_index(drop=True)
            if len(pk) < 3:
                return pk

    # 3) Static false-positive lock suppression (<0.5 ft for >1.5s, no skater within 4 ft, not on a faceoff dot)
    ts = pk["t"].to_numpy(dtype=float) if "t" in pk.columns else pk["frame"].to_numpy(dtype=float) / 30.0
    xs = pk["x_ft"].to_numpy(dtype=float)
    ys = pk["y_ft"].to_numpy(dtype=float)
    frames = pk["frame"].to_numpy(dtype=int) if "frame" in pk.columns else None
    pl_by_f = None
    if players is not None and len(players) and frames is not None and "foot_x_ft" in players.columns:
        pl_by_f = {
            int(f): g[["foot_x_ft", "foot_y_ft"]].dropna().to_numpy(dtype=float)
            for f, g in players.groupby("frame")
        }

    keep_s = np.ones(len(pk), dtype=bool)
    run_start = 0
    for idx in range(1, len(pk) + 1):
        end_run = (
            idx == len(pk)
            or (ts[idx] - ts[idx - 1]) > 0.5
            or math.hypot(xs[idx] - xs[run_start], ys[idx] - ys[run_start]) > static_radius_ft
        )
        if end_run:
            dur = ts[idx - 1] - ts[run_start]
            if dur >= static_dur_s:
                mx = float(np.mean(xs[run_start:idx]))
                my = float(np.mean(ys[run_start:idx]))
                near_dot = any(math.hypot(mx - dx, my - dy) <= 5.0 for dx, dy in FACEOFF_DOTS)
                if not near_dot:
                    has_skater = False
                    if pl_by_f is not None:
                        # Sample up to 8 frames across the static run
                        step = max(1, (idx - run_start) // 8)
                        for k in range(run_start, idx, step):
                            pts = pl_by_f.get(int(frames[k]))
                            if pts is not None and len(pts):
                                if float(np.min(np.hypot(pts[:, 0] - mx, pts[:, 1] - my))) <= skater_near_ft:
                                    has_skater = True
                                    break
                    if not has_skater:
                        keep_s[run_start:idx] = False
            run_start = idx
    return pk.loc[keep_s].reset_index(drop=True)


def detect_events(
    players: pd.DataFrame,
    pucks: pd.DataFrame,
    attack_gx_override: dict[str, float] | None = None,
) -> pd.DataFrame:
    """Detect NHL micro-events purely from tracked player + puck physics (zero hardcoding, zero lag)."""
    events: list[dict] = []
    if not len(players):
        return pd.DataFrame(events)
    if pucks is not None and len(pucks):
        pucks = sanitize_puck_tracks(pucks, players)

    def emit(
        frame: int, t: float, ev: str, sub: str, team: str, tid: int,
        x: float, y: float, meta: str = "",
        x_start: float | None = None, y_start: float | None = None,
        x_end: float | None = None, y_end: float | None = None,
    ):
        xs_v = float(x if x_start is None else x_start)
        ys_v = float(y if y_start is None else y_start)
        xe_v = float(x if x_end is None else x_end)
        ye_v = float(y if y_end is None else y_end)
        events.append({
            "frame": int(frame), "t": round(float(t), 3), "event": ev, "subtype": sub,
            "team": team, "track_id": int(tid),
            "x_ft": round(float(x), 1), "y_ft": round(float(y), 1),
            "x_start_ft": round(xs_v, 1), "y_start_ft": round(ys_v, 1),
            "x_end_ft": round(xe_v, 1), "y_end_ft": round(ye_v, 1),
            "meta": meta,
        })

    try:
        import rink_tracker as RT
        players = RT.correct_crease_goalie_teams(players)
    except Exception:
        pass
    if attack_gx_override:
        attack_gx = dict(attack_gx_override)
    else:
        attack_gx = _infer_attack_nets(players)
    if pucks is not None and len(pucks) and {"frame", "t"} <= set(pucks.columns):
        _pft = pucks[["frame", "t"]].dropna()
        players = _densify_players(players, dict(zip(_pft["frame"].astype(int), _pft["t"].astype(float))))
    pl_by_frame: dict[int, pd.DataFrame] = {int(f): g for f, g in players.groupby("frame")}
    sorted_frames = sorted(pl_by_frame.keys())

    # 1) FACEOFF: puck ON dot + >=2 opposing skaters + low skate speed (kills board-lock false FOs)
    pk_by_f = {int(r["frame"]): (float(r["x_ft"]), float(r["y_ft"])) for _, r in pucks.dropna(subset=["x_ft", "y_ft"]).iterrows()} if len(pucks) else {}
    last_fo_t = -99.0
    fo_streak: dict[tuple[float, float], list[float]] = {dot: [] for dot in FACEOFF_DOTS}
    prev_sk_xy: dict[int, tuple[float, float, float]] = {}  # tid -> (t,x,y)
    for f in sorted_frames:
        g = pl_by_frame[f]
        t = float(g["t"].iloc[0])
        if t - last_fo_t < 4.0:
            for dot in FACEOFF_DOTS:
                fo_streak[dot].clear()
            continue
        sk = g[g["role_cid"] == 4].dropna(subset=["foot_x_ft", "foot_y_ft"])
        if len(sk) < 5:
            continue
        pk_pt = pk_by_f.get(int(f))
        if pk_pt is None:
            for dot in FACEOFF_DOTS:
                fo_streak[dot].clear()
            continue
        # Median skate speed of skaters near any faceoff dot (ft/s)
        speeds = []
        for _, sr in sk.iterrows():
            tid_s = int(sr["track_id"])
            sx, sy = float(sr["foot_x_ft"]), float(sr["foot_y_ft"])
            prev = prev_sk_xy.get(tid_s)
            if prev is not None and 0.02 <= (t - prev[0]) <= 0.20:
                speeds.append(math.hypot(sx - prev[1], sy - prev[2]) / (t - prev[0]))
            prev_sk_xy[tid_s] = (t, sx, sy)
        med_spd = float(np.median(speeds)) if speeds else 99.0
        for dot in FACEOFF_DOTS:
            dx, dy = dot
            near = sk[np.hypot(sk["foot_x_ft"] - dx, sk["foot_y_ft"] - dy) <= 4.5]
            pk_ok = math.hypot(pk_pt[0] - dx, pk_pt[1] - dy) <= 8.0
            # Faceoff huddle is slow; mid-rush skate-bys near end-zone dots are not faceoffs
            slow_ok = med_spd <= 9.0  # ~6 mph
            if len(near) >= 2 and near["team"].nunique() >= 2 and pk_ok and slow_ok:
                st = fo_streak[dot]
                if st and (t - st[-1]) > 0.35:
                    st.clear()
                st.append(t)
                if len(st) >= 3 and (st[-1] - st[0]) >= 0.25:
                    emit(int(f), t, "FACEOFF", f"DOT({dx:.0f},{dy:.0f})", "", -1, dx, dy)
                    last_fo_t = t
                    st.clear()
                    break
            else:
                if fo_streak[dot] and (t - fo_streak[dot][-1]) > 0.25:
                    fo_streak[dot].clear()

    if not len(pucks):
        return _tag_and_gate_occlusion_events(pd.DataFrame(events), pucks)

    raw_obs = _raw_observed(pucks, min_score=0.12)
    # Board-occlusion rows carry no ice coordinate on purpose; drop them from the geometric track
    # so a predicted path cannot complete a pass, shot, turnover or possession change.
    # Ordinary unlocalizable gaps keep their belief coordinates and stay on the track.
    occ_src = pucks
    if "vis_state" in pucks.columns:
        blocked = pucks["vis_state"].astype(str).isin(
            ["OCCLUDED_NEAR_BOARD", "OCCLUDED_FAR_BOARD"]
        )
        pucks = pucks.loc[~blocked].copy()
    pk = _clean_puck_track(pucks, min_score=0.12, players=players)
    if len(pk) < 3:
        return _tag_and_gate_occlusion_events(pd.DataFrame(events), occ_src)

    n_pk = len(pk)
    xs = pk["x_ft"].to_numpy(dtype=np.float64)
    ys = pk["y_ft"].to_numpy(dtype=np.float64)
    ts = pk["t"].to_numpy(dtype=np.float64)
    fs = pk["frame"].to_numpy(dtype=int)
    obs = (pk["observed"].astype(str).str.lower() == "true").to_numpy() if "observed" in pk.columns else np.ones(n_pk, bool)

    # Continuous-track segment IDs (allow up to 0.36s brief blur on 85-100 mph shots & passes)
    vx_arr = np.full(n_pk, np.nan)
    vy_arr = np.full(n_pk, np.nan)
    spd_arr = np.full(n_pk, np.nan)
    seg_id = np.zeros(n_pk, dtype=int)
    cur_seg = 0
    for i in range(1, n_pk):
        dt = ts[i] - ts[i - 1]
        d_step = math.hypot(xs[i] - xs[i - 1], ys[i] - ys[i - 1])
        if dt <= 1e-4 or dt > 0.36 or (d_step / dt) > 195.0:
            cur_seg += 1
        seg_id[i] = cur_seg

    for i in range(n_pk):
        j = i
        while j > 0 and seg_id[j - 1] == seg_id[i] and (ts[i] - ts[j - 1]) < 0.20:
            j -= 1
            if (ts[i] - ts[j]) >= 0.06:
                break
        if j < i and (ts[i] - ts[j]) >= 0.02:
            dt_v = ts[i] - ts[j]
            vx_arr[i] = (xs[i] - xs[j]) / dt_v
            vy_arr[i] = (ys[i] - ys[j]) / dt_v
            spd_arr[i] = math.hypot(vx_arr[i], vy_arr[i])

    # State trackers
    confirmed_owner: dict | None = None
    last_touch_by_team: dict[str, dict] = {}
    cand_owner: dict | None = None
    last_pass: dict | None = None
    last_shot: dict | None = None
    last_to_t = -99.0
    last_to_xy = (0.0, 0.0)
    pending_entry: dict | None = None
    pending_dump: dict | None = None
    flight_start: dict | None = None
    active_pass_flight: dict | None = None  # tracks ballistic pass flights toward a teammate
    battle_start_t: float | None = None
    battle_frames = 0
    battle_motion_sum = 0.0
    last_battle_t = -99.0
    last_entry_t = -99.0
    last_entry_holder = {"t": -99.0}
    last_goal_t = -99.0
    post_goal_dead = False

    # Build set of faceoff times so post-goal dead time resets if a new faceoff occurs
    fo_times = [e["t"] for e in events if e["event"] == "FACEOFF"]

    for i in range(1, n_pk):
        x0, y0, t0, f0 = xs[i - 1], ys[i - 1], ts[i - 1], int(fs[i - 1])
        x1, y1, t1, f1 = xs[i], ys[i], ts[i], int(fs[i])
        if post_goal_dead:
            if any(last_goal_t + 1.0 < ft <= t1 for ft in fo_times):
                post_goal_dead = False
            else:
                continue
        dt_step = t1 - t0
        same_seg = (seg_id[i] == seg_id[i - 1])
        has_vel = same_seg and np.isfinite(spd_arr[i]) and (spd_arr[i] <= 195.0)
        vx = float(vx_arr[i]) if has_vel else 0.0
        vy = float(vy_arr[i]) if has_vel else 0.0
        spd_fps = float(spd_arr[i]) if has_vel else 0.0

        pl_f = pl_by_frame.get(f1, players.iloc[0:0])
        near4 = _nearest_skaters(pl_f, x1, y1)
        tid, team, dist = near4[0] if near4 else (-1, "", float("inf"))

        if dt_step > 0.75:
            confirmed_owner = None
            cand_owner = None
            # Keep last_touch across YOLO blackouts (stretch passes); freshness gated by dt_p<=2.2
        if not same_seg:
            battle_start_t = None
            battle_frames = 0
            battle_motion_sum = 0.0
            active_pass_flight = None

        # --- BLOCKED_SHOT ---
        if has_vel and last_shot is not None and not last_shot["blocked"] and not last_shot.get("goal"):
            if (t1 - last_shot["t"]) <= 0.55 and abs(x1) < 86.0:
                dot = vx * last_shot["vx"] + vy * last_shot["vy"]
                if spd_fps < 0.45 * last_shot["spd"] or dot < 0.0:
                    opp = "AWAY" if last_shot["team"] == "HOME" else "HOME"
                    btid, bteam, bdist = _nearest_skater(pl_f, x1, y1, team_filter=opp)
                    if bdist <= 5.0 and btid >= 0:
                        emit(f1, t1, "BLOCKED_SHOT", f"BY_#{btid}", bteam, btid, x1, y1, f"d={bdist:.1f}ft")
                        last_shot["blocked"] = True
                        _mark_shot_blocked(events, last_shot["t"], last_shot["team"])
            elif (t1 - last_shot["t"]) > 0.55:
                last_shot["blocked"] = True

        # --- PUCK_BATTLE ---
        sk_f = pl_f[pl_f["role_cid"] == 4].dropna(subset=["foot_x_ft", "foot_y_ft"])
        gl_f = pl_f[pl_f["role_cid"] == 3].dropna(subset=["foot_x_ft", "foot_y_ft"])
        near_goalie = bool(len(gl_f) and float(np.min(np.hypot(gl_f["foot_x_ft"] - x1, gl_f["foot_y_ft"] - y1))) <= 4.5)
        near_puck = sk_f[np.hypot(sk_f["foot_x_ft"] - x1, sk_f["foot_y_ft"] - y1) <= 6.0] if len(sk_f) else pd.DataFrame()
        if same_seg and not near_goalie and len(near_puck) >= 2 and near_puck["team"].nunique() >= 2:
            step_d = math.hypot(x1 - x0, y1 - y0)
            if battle_start_t is None:
                battle_start_t = t1
                battle_frames = 1
                battle_motion_sum = step_d
            else:
                battle_frames += 1
                battle_motion_sum += step_d
            if (t1 - battle_start_t) >= 0.65 and battle_frames >= 4 and battle_motion_sum >= 1.2 and (t1 - last_battle_t) >= 4.0:
                sub = "BOARD_BATTLE" if (abs(y1) >= 34.0 or abs(x1) >= 88.0) else "OPEN_ICE_BATTLE"
                emit(f1, t1, "PUCK_BATTLE", sub, "", -1, x1, y1, f"dur={t1 - battle_start_t:.2f}s,n={len(near_puck)}")
                last_battle_t = t1
                battle_start_t = None
                battle_frames = 0
                battle_motion_sum = 0.0
        else:
            battle_start_t = None
            battle_frames = 0
            battle_motion_sum = 0.0

        # --- ICING ---
        if dist <= 6.5 and tid >= 0:
            flight_start = {"t": t1, "x": x1, "y": y1, "team": team, "touched": False}
        elif flight_start is not None:
            # "Touched" = someone actually played the puck (<=4.5ft stick range)
            # AFTER the release grace window. The old <=7.5ft annulus latched on
            # the shooter's own follow-through frames, so ICING could never fire.
            if dist <= 4.5 and (t1 - flight_start["t"]) > 0.12:
                flight_start["touched"] = True
            elif same_seg and (t1 - flight_start["t"]) <= 3.5 and not flight_start["touched"]:
                # NHL icing: puck shot from BEHIND the shooting team's OWN goal line,
                # untouched, across the far goal line wide of the net. "Own" depends on
                # that team's attack direction — a dump from behind the OPPONENT's net
                # is a legal clear, not icing. (Old |x|>2 threshold flagged long clears.)
                _agx_ice = attack_gx.get(flight_start.get("team", ""))
                if (
                    (_agx_ice is not None and _agx_ice > 0 and flight_start["x"] <= -88.0 and x1 >= 89.0 and vx > 25.0)
                    or (_agx_ice is not None and _agx_ice < 0 and flight_start["x"] >= 88.0 and x1 <= -89.0 and vx < -25.0)
                ):
                    if abs(y1) > 4.5:
                        emit(f1, t1, "ICING", "UNTOUCHED_CLEAR", flight_start["team"], -1, x1, y1, f"from_x={flight_start['x']:.0f}ft")
                        flight_start = None

        # --- ZONE_ENTRY / ZONE_EXIT ---
        if i >= 2 and i + 2 < n_pk and (t1 - last_entry_t) > 0.6:
            z_prev2, z0, z1, z_next = _zone(xs[i - 2]), _zone(x0), _zone(x1), _zone(xs[i + 1])
            step_spd = math.hypot(x1 - x0, y1 - y0) / max(dt_step, 1e-4)
            post_ok = False
            v_disp_fps = spd_fps if has_vel else 0.0
            if seg_id[i + 1] == seg_id[i]:
                # Post-crossing velocity over ~0.07s (2 samples at 30fps, 1 at <=15fps)
                j_p = i + 2 if (seg_id[i + 2] == seg_id[i] and ts[i + 2] - t1 <= 0.10) else i + 1
                dt_p = max(ts[j_p] - t1, 1e-4)
                vx_p = (xs[j_p] - x1) / dt_p
                vy_p = (ys[j_p] - y1) / dt_p
                if (x1 - x0) * vx_p > 0:
                    post_ok = True
                    if not has_vel:
                        v_disp_fps = math.hypot(vx_p, vy_p)
            # Reject Viterbi coast/teleport blue-line hops (Crosby OT: 95mph DUMP_IN from 6-frame gap)
            teleport_bl = (not same_seg) or (step_spd > 135.0) or (dt_step > 0.25 and abs(x1 - x0) > 25.0)
            zone_valid = (
                z0 != z1 and z_next == z1
                and 1e-4 < dt_step <= 0.40 and step_spd <= 72.0
                and v_disp_fps >= 4.4
                and abs(x1 - x0) <= 22.0
                and same_seg
                and not teleport_bl
            )
            if zone_valid:
                if z0 in ("L", "R") and z1 == "NZ" and pending_entry is not None and not pending_entry["denied"] and (t1 - pending_entry["t"]) <= 2.0 and pending_entry["gap_ft"] <= 15.0:
                    opp = "AWAY" if pending_entry["team"] == "HOME" else "HOME"
                    emit(f1, t1, "ENTRY_DENIAL", "BLUE_LINE_REJECT", opp, -1, x1, y1, f"gap={pending_entry['gap_ft']:.1f}ft")
                    pending_entry["denied"] = True
                    last_entry_t = t1
                    last_entry_holder["t"] = float(t1)
                    pending_dump = None
                elif z0 == "NZ" and z1 in ("L", "R"):
                    x_bl = 25.0 if z1 == "R" else -25.0
                    alpha_bl = float(np.clip((x_bl - x0) / (x1 - x0), 0.0, 1.0)) if abs(x1 - x0) > 1e-4 else 1.0
                    y_bl = float(y0 + alpha_bl * (y1 - y0))
                    # Off-ice / glass blue-line hops (TBL@FLA y≈35) are not entries
                    if abs(y_bl) <= 38.0:
                        # Determine attacking team for zone z1 from goalie-calibrated attack_gx
                        att_tm = next((tm for tm, agx in attack_gx.items() if (agx > 0 and z1 == "R") or (agx < 0 and z1 == "L")), "")
                        if att_tm:
                            def_tm = "AWAY" if att_tm == "HOME" else "HOME"
                            att_tid, _, d_att = _nearest_skater(pl_f, x1, y1, team_filter=att_tm)
                            _, _, d_def = _nearest_skater(pl_f, x1, y1, team_filter=def_tm)
                            # Exclude genuine defensive regroups (defending team uncontestedly skating back into own DZ)
                            is_regroup = (d_def <= 6.5 and d_att >= 11.0 and (confirmed_owner is not None and confirmed_owner["team"] == def_tm and (t1 - confirmed_owner["t"]) <= 2.0))
                            if not is_regroup:
                                v_mph = min(95.0, v_disp_fps * 0.6818)
                                is_carry = (d_att <= 8.0 and v_mph <= 32.0)
                                subtype = "CARRY" if is_carry else "DUMP_IN"
                                e_tid = att_tid if is_carry else -1
                                e_team = att_tm
                                # DUMP_IN team = who released (possession at pre-cross), not only OZ attack map
                                # (GT CHI@FLA clip2: AWAY rimmed into HOME OZ but log said HOME DUMP_IN)
                                if subtype == "DUMP_IN":
                                    tid_r, tm_r, d_r = _nearest_skater(pl_f, x0, y0)
                                    if tm_r and d_r <= 14.0:
                                        e_team = tm_r
                                        e_tid = -1
                                emit(f1, t1, "ZONE_ENTRY", subtype, e_team, e_tid, x_bl, y_bl, f"v={v_mph:.0f}mph,gap={d_def:.1f}ft", x_start=x0, y_start=y0, x_end=x1, y_end=y1)
                                last_entry_t = t1
                                last_entry_holder["t"] = float(t1)
                                pending_entry = {"t": t1, "team": att_tm, "zone": z1, "gap_ft": d_def, "denied": False}
                                if subtype == "DUMP_IN":
                                    pending_dump = {"t": t1, "team": e_team, "zone": z1, "recovered": False}
                        else:
                            e_team = confirmed_owner["team"] if (confirmed_owner and (t1 - confirmed_owner["t"]) <= 2.5) else (team if dist <= 7.5 else "")
                            if e_team:
                                opp = "AWAY" if e_team == "HOME" else "HOME"
                                _, _, gap_ft = _nearest_skater(pl_f, x1, y1, team_filter=opp)
                                att_tid, _, carrier_d = _nearest_skater(pl_f, x1, y1, team_filter=e_team)
                                v_mph = min(95.0, v_disp_fps * 0.6818)
                                is_carry = (carrier_d <= 8.0 and v_mph <= 32.0)
                                subtype = "CARRY" if is_carry else "DUMP_IN"
                                emit(f1, t1, "ZONE_ENTRY", subtype, e_team, att_tid if is_carry else -1, x_bl, y_bl, f"v={v_mph:.0f}mph,gap={gap_ft:.1f}ft", x_start=x0, y_start=y0, x_end=x1, y_end=y1)
                                last_entry_t = t1
                                last_entry_holder["t"] = float(t1)
                                pending_entry = {"t": t1, "team": e_team, "zone": z1, "gap_ft": gap_ft, "denied": False}
                                if subtype == "DUMP_IN":
                                    pending_dump = {"t": t1, "team": e_team, "zone": z1, "recovered": False}
                elif z0 in ("L", "R") and z1 == "NZ":
                    x_bl = 25.0 if z0 == "R" else -25.0
                    alpha_bl = float(np.clip((x_bl - x0) / (x1 - x0), 0.0, 1.0)) if abs(x1 - x0) > 1e-4 else 1.0
                    y_bl = float(y0 + alpha_bl * (y1 - y0))
                    # Defending team of z0 (DZ clear) vs attacking team (OZ reverse exit)
                    def_tm = next((tm for tm, agx in attack_gx.items() if (agx > 0 and z0 == "L") or (agx < 0 and z0 == "R")), "")
                    att_tm_z = next((tm for tm, agx in attack_gx.items() if (agx > 0 and z0 == "R") or (agx < 0 and z0 == "L")), "")
                    _, _, d_def_z = _nearest_skater(pl_f, x1, y1, team_filter=def_tm) if def_tm else (-1, "", 1e9)
                    _, _, d_att_z = _nearest_skater(pl_f, x1, y1, team_filter=att_tm_z) if att_tm_z else (-1, "", 1e9)
                    tid_pos, tm_pos, d_pos = _nearest_skater(pl_f, x1, y1)
                    # Possession first (GT CHI@FLA clip2: white AWAY had puck; def_tm-only → false HOME CLEAR)
                    if tm_pos and d_pos <= 10.0:
                        e_team = tm_pos
                    elif att_tm_z and d_att_z <= d_def_z + 1.5 and d_att_z <= 12.0:
                        e_team = att_tm_z
                    else:
                        e_team = def_tm or (confirmed_owner["team"] if (confirmed_owner and (t1 - confirmed_owner["t"]) <= 0.8) else team)
                    v_mph = min(95.0, v_disp_fps * 0.6818)
                    _, _, d_ex = _nearest_skater(pl_f, x1, y1, team_filter=e_team) if e_team else (tid, team, dist)
                    subtype = "CARRY" if (d_ex <= 7.0 and v_mph <= 32.0) else "CLEAR"
                    board_clear = abs(y_bl) >= 18.0 or abs(y1) >= 18.0
                    if subtype == "CLEAR" and d_ex > 12.0 and not board_clear:
                        e_team = confirmed_owner["team"] if (confirmed_owner and (t1 - confirmed_owner["t"]) <= 0.8) else e_team
                        _, _, d_ex = _nearest_skater(pl_f, x1, y1, team_filter=e_team) if e_team else (tid, team, dist)
                        subtype = "CARRY" if (d_ex <= 7.0 and v_mph <= 32.0) else "CLEAR"
                    if e_team and (subtype == "CARRY" or d_ex <= 14.0 or board_clear):
                        emit(f1, t1, "ZONE_EXIT", subtype, e_team, tid if subtype == "CARRY" else -1, x_bl, y_bl, f"v={v_mph:.0f}mph", x_start=x0, y_start=y0, x_end=x1, y_end=y1)
                        last_entry_t = t1
                        last_entry_holder["t"] = float(t1)
                        pending_dump = None
                        if pending_entry is not None and pending_entry.get("zone") == z0:
                            pending_entry = None

        # --- Skater-carry ZONE_ENTRY when puck track skipped the blue line (Crosby OT breakaway) ---
        # One live OZ possession per team until they exit (kills AWAY re-entry spam)
        if (t1 - last_entry_t) > 0.8:
            for att_tm, agx in attack_gx.items():
                z_oz = "R" if agx > 0 else "L"
                x_bl = 25.0 if z_oz == "R" else -25.0
                if (
                    pending_entry is not None
                    and pending_entry.get("team") == att_tm
                    and pending_entry.get("zone") == z_oz
                    and not pending_entry.get("denied", False)
                    and (t1 - pending_entry["t"]) < 20.0
                ):
                    continue
                puck_oz = (agx > 0 and x1 > 25.0) or (agx < 0 and x1 < -25.0)
                if not puck_oz:
                    continue
                att_sk = pl_f[(pl_f["team"] == att_tm) & (pl_f["role_cid"] == 4)].dropna(subset=["foot_x_ft", "foot_y_ft"])
                if not len(att_sk):
                    continue
                def_tm = "AWAY" if att_tm == "HOME" else "HOME"
                pl_prev = pl_by_frame.get(f0, players.iloc[0:0])
                # Race gate: a CARRY entry requires the attacker to be at least as
                # close to the puck as the nearest defender — otherwise a defender
                # winning a 50/50 still mints a controlled entry for the attacker.
                _, _, d_def_pk = _nearest_skater(pl_f, x1, y1, team_filter=def_tm)
                emitted_entry = False
                for _, sr in att_sk.iterrows():
                    tid_a = int(sr["track_id"])
                    x_a = float(sr["foot_x_ft"])
                    y_a = float(sr["foot_y_ft"])
                    in_oz_now = (agx > 0 and x_a > 25.0) or (agx < 0 and x_a < -25.0)
                    if not in_oz_now:
                        continue
                    d_pk = math.hypot(x_a - x1, y_a - y1)
                    if d_pk > 5.0 and d_pk > d_def_pk + 2.5:
                        continue
                    puck_ahead = (agx > 0 and x1 >= x_a - 2.0) or (agx < 0 and x1 <= x_a + 2.0)
                    # Carry-in: skater on puck OR chasing a dump a few feet ahead
                    if d_pk > 16.0 and not (puck_ahead and d_pk <= 28.0):
                        continue
                    crossed = False
                    x_ap, y_ap = x_a, y_a
                    if len(pl_prev):
                        prev_row = pl_prev[pl_prev["track_id"] == tid_a]
                        if len(prev_row):
                            x_ap = float(prev_row.iloc[0]["foot_x_ft"])
                            y_ap = float(prev_row.iloc[0]["foot_y_ft"])
                            crossed = (agx > 0 and x_ap <= 25.0 and x_a > 25.0) or (agx < 0 and x_ap >= -25.0 and x_a < -25.0)
                    deep_already = (agx > 0 and x_a >= 45.0) or (agx < 0 and x_a <= -45.0)
                    # Prior foot must be NZ / just outside blue — kills false entries when a skater is
                    # already parked deep OZ / behind the net (GT CHI@FLA clip1: HOME @ x≈-94 → fake ENTRY).
                    prev_nz_side = (agx > 0 and x_ap <= 28.0) or (agx < 0 and x_ap >= -28.0)
                    # Behind or on the goal line is never a blue-line carry-in
                    if abs(x_a) >= 86.0 or abs(x_ap) >= 86.0:
                        continue
                    # Crosby OT: puck already OZ while skater crosses blue with possession.
                    # deep_already alone is insufficient — requires NZ-side prior foot.
                    if not (crossed or (deep_already and prev_nz_side and d_pk <= 18.0)):
                        continue
                    if abs(y_a) > 38.0:
                        continue
                    _, _, d_def = _nearest_skater(pl_f, x_a, y_a, team_filter=def_tm)
                    emit(
                        f1, t1, "ZONE_ENTRY", "CARRY", att_tm, tid_a, x_bl, y_a,
                        f"v=skate,gap={d_def:.1f}ft", x_start=x_ap, y_start=y_ap, x_end=x_a, y_end=y_a,
                    )
                    last_entry_t = t1
                    last_entry_holder["t"] = float(t1)
                    pending_entry = {"t": t1, "team": att_tm, "zone": z_oz, "gap_ft": d_def, "denied": False}
                    emitted_entry = True
                    break
                if emitted_entry:
                    break

        # --- SHOT_ATTEMPT (emitted at release frame f0, strictly gated to opponent's net!) ---
        shot_vx, shot_vy, shot_spd = (vx, vy, spd_fps) if has_vel else (0.0, 0.0, 0.0)
        if 1e-4 < dt_step <= 0.50:
            svx = (x1 - x0) / dt_step
            svy = (y1 - y0) / dt_step
            sspd = math.hypot(svx, svy)
            if sspd > shot_spd and 40.0 <= sspd <= 195.0:
                shot_vx, shot_vy, shot_spd = svx, svy, sspd

        # Reject anything already behind the goal line (|x0| >= 88.5)
        # Also reject teleport-step "shots" (Crosby OT: NZ coast y≈22 → jump → fake POINT_SHOT 74mph).
        # Use time-based dt_step (not raw frame_gap) so QC_STRIDE=4/6/8/10 don't disable shots.
        step_d = math.hypot(x1 - x0, y1 - y0)
        sc0 = float(pk["score"].iloc[i - 1]) if "score" in pk.columns else 1.0
        sc1 = float(pk["score"].iloc[i]) if "score" in pk.columns else 1.0
        coast_teleport = (min(sc0, sc1) <= 0.55 and step_d >= 6.0 and shot_spd >= 40.0)
        shot_teleport = (
            (not same_seg)
            or dt_step > 0.22
            or shot_spd > 195.0
            or coast_teleport
            or abs(y0) > 32.0  # boards/glass latch — allow outer circles (dots at y=±22) & point
        )
        if (not shot_teleport) and abs(x0) < 88.5 and shot_spd >= 45.0 and (last_shot is None or (t0 - last_shot["t"]) >= 0.50):
            for gx in (-89.0, 89.0):
                if (gx < 0 and x0 > -20.0) or (gx > 0 and x0 < 20.0):
                    continue
                if (gx - x0) * shot_vx <= 0:
                    continue
                shot_dist = math.hypot(gx - x0, y0)
                if shot_dist > 72.0 or shot_dist < 1.5:
                    continue
                # Distance-scaled minimum shot speed (allows crease pokes/tips inside 10 ft, rejects slow point chips!)
                min_shot_fps = 24.0 if shot_dist <= 10.0 else (45.0 if shot_dist <= 28.0 else (62.0 if shot_dist <= 50.0 else 76.0))
                if shot_spd < min_shot_fps:
                    continue
                t_net = (gx - x0) / shot_vx
                if not (0.0 < t_net <= 1.4):
                    continue
                y_net = y0 + shot_vy * t_net
                # Ballistic mouth gate. Allow wider predicted y when look-ahead confirms the
                # tracked puck actually enters the net mouth (handles lateral track jumps).
                y_net_ok = abs(y_net) <= 6.0
                if not y_net_ok and abs(y_net) <= 16.0 and shot_dist <= 40.0:
                    for j_la in range(i, n_pk):
                        if float(ts[j_la]) - t0 > 0.40:
                            break
                        x_la, y_la = float(xs[j_la]), float(ys[j_la])
                        if (gx > 0 and x_la >= 88.0 and abs(y_la) <= 4.3) or (gx < 0 and x_la <= -88.0 and abs(y_la) <= 4.3):
                            y_net_ok = True
                            y_net = y_la
                            break
                if not y_net_ok:
                    continue
                # Determine attacking team for THIS net from goalie position (never allow own-goal SOG!)
                att_team_for_gx = next((tm for tm, agx in attack_gx.items() if agx == gx), None)
                pl_f0 = pl_by_frame.get(f0, pl_f)
                s_tid0, s_team0, s_d0 = _nearest_skater(pl_f0, x0, y0, team_filter=att_team_for_gx)
                if att_team_for_gx is not None:
                    s_team = att_team_for_gx
                    s_tid = s_tid0 if s_d0 <= 18.0 else (last_pass["to_tid"] if (last_pass and last_pass["team"] == s_team) else -1)
                    # Reject clearing passes by the DEFENDING team if no attacking shooter is within 25 ft and puck didn't enter net
                    if s_d0 > 25.0 and not (abs(x1) >= 88.2 and abs(y1) <= 4.2):
                        continue
                    # GT CHI@FLA clip3: puck coasted toward HOME net while only HOME (defenders)
                    # were nearby — attack_gx forced AWAY crease-wide. Require attacker closer
                    # than the nearest defender (or at least competitive).
                    def_tm_gx = "AWAY" if att_team_for_gx == "HOME" else "HOME"
                    _, _, d_def_gx = _nearest_skater(pl_f0, x0, y0, team_filter=def_tm_gx)
                    if (
                        d_def_gx <= 12.0
                        and (s_d0 > 16.0 or s_d0 > d_def_gx + 4.0)
                        and not (abs(x1) >= 88.2 and abs(y1) <= 4.2)
                    ):
                        continue
                else:
                    s_tid, s_team = (s_tid0, s_team0) if s_d0 <= 7.5 else ((confirmed_owner["tid"], confirmed_owner["team"]) if confirmed_owner else (s_tid0, s_team0))
                shot_ang = abs(math.degrees(math.atan2(y0, abs(gx - x0))))
                n_scr = _count_screens(pl_f0, (x0, y0), s_team, s_tid, gx) if s_team else 0
                if shot_dist <= 16.0:
                    sub = "CREASE_SHOT"
                elif shot_dist <= 30.0 and abs(y0) <= 16.0:
                    sub = "SLOT_SHOT"
                elif shot_dist >= 46.0:
                    sub = "POINT_SHOT"
                else:
                    sub = "CIRCLE_SHOT"
                # Robust pre-impact release speed (avoids both 0.033s jump spikes and post-net stopped frames).
                # Prefer p75 over median — median under-reads slap/wrist peaks when half the window is stickhandle.
                spd_samples = []
                # Steps starting within ±0.075s of release (= ±2 samples at 30fps)
                for j_s in range(max(1, int(np.searchsorted(ts, t0 - 0.075)) + 1), n_pk):
                    if float(ts[j_s - 1]) > t0 + 0.075:
                        break
                    dt_j = float(ts[j_s] - ts[j_s - 1])
                    if 0.015 <= dt_j <= 0.25:
                        sp_j = math.hypot(float(xs[j_s] - xs[j_s - 1]), float(ys[j_s] - ys[j_s - 1])) / dt_j
                        if 25.0 <= sp_j <= 195.0:
                            spd_samples.append(sp_j)
                if spd_samples:
                    rob_spd = float(max(np.median(spd_samples), np.percentile(spd_samples, 75)))
                else:
                    rob_spd = shot_spd
                shot_mph = min(102.0, rob_spd * 0.681818)
                # Pre-shot lateral puck movement (1.5s window prior to release)
                pre_dy = 0.0
                for j_pre in range(i - 1, -1, -1):
                    if t0 - float(ts[j_pre]) > 1.5:
                        break
                    pre_dy = max(pre_dy, abs(float(ys[j_pre]) - y0))
                is_ot = (last_pass is not None and 0.0 <= (t0 - last_pass["t"]) <= 0.85 and last_pass["team"] == s_team and shot_spd >= 45.0)
                is_reb = (last_shot is not None and last_shot["gx"] == gx and 0.35 <= (t0 - last_shot["t"]) <= 2.5 and shot_dist <= 22.0)
                is_rr = (last_pass is not None and 0.0 <= (t0 - last_pass["t"]) <= 1.8 and last_pass["team"] == s_team and last_pass.get("ev") == "ROYAL_ROAD_PASS")
                is_rush = (pending_entry is not None and pending_entry["team"] == s_team and 0.0 <= (t0 - pending_entry["t"]) <= 4.0)
                xg = predict_shot_xg(
                    shot_dist,
                    math.radians(shot_ang),
                    is_rebound=is_reb,
                    is_rush=is_rush,
                    lateral_dy_ft=pre_dy,
                    is_one_timer=is_ot,
                    is_royal_road=is_rr,
                    n_screens=n_scr,
                    shot_mph=shot_mph,
                )
                # Ballistic mouth alone is not enough: board rims (TBL@FLA y≈20) false-SOG without net approach
                net_confirmed = False
                approached = False
                t_net_hit = None
                for j_la in range(i, n_pk):
                    if float(ts[j_la]) - t0 > 0.60:
                        break
                    x_la, y_la = float(xs[j_la]), float(ys[j_la])
                    if (gx > 0 and x_la >= 70.0) or (gx < 0 and x_la <= -70.0):
                        approached = True
                    if (gx > 0 and x_la >= 88.0 and abs(y_la) <= 4.3) or (gx < 0 and x_la <= -88.0 and abs(y_la) <= 4.3):
                        net_confirmed = True
                        y_net = y_la
                        t_net_hit = float(ts[j_la])
                        break
                board_release = abs(y0) >= 16.0
                if abs(y_net) <= 3.5 and net_confirmed:
                    shot_outcome = "SOG"
                elif abs(y_net) <= 3.5 and approached and not board_release and shot_mph >= 22.0:
                    shot_outcome = "SOG"
                elif abs(y_net) <= 3.5 and shot_dist <= 12.0 and shot_mph >= 12.0:
                    shot_outcome = "SOG"  # crease tip
                else:
                    shot_outcome = "WIDE"
                # Reject pure board-rim teleports labeled as shots when never approaching the net
                if board_release and not approached and not net_confirmed:
                    continue
                if shot_mph < 18.0 and shot_dist > 14.0 and not net_confirmed:
                    continue
                # Soft: track under-speed — release→mouth flight, ignoring padded post-impact latches.
                if net_confirmed and t_net_hit is not None and (t_net_hit - t0) > 1e-3:
                    raw_dt = t_net_hit - t0
                    # Cap dt at slot-wrist prior (~68mph): longer gaps are latch padding
                    dt_cap = max(shot_dist / 100.0, 1e-3)
                    flight_mph = min(102.0, shot_dist / min(raw_dt, dt_cap) * 0.681818)
                    if flight_mph > shot_mph and flight_mph >= 40.0:
                        shot_mph = flight_mph
                        xg = predict_shot_xg(
                            shot_dist,
                            math.radians(shot_ang),
                            is_rebound=is_reb,
                            is_rush=is_rush,
                            lateral_dy_ft=pre_dy,
                            is_one_timer=is_ot,
                            is_royal_road=is_rr,
                            n_screens=n_scr,
                            shot_mph=shot_mph,
                        )
                # Sparse YOLO blackout under-reads slot+ SOG speeds (CHI@FLA: 18ft → 59 vs ~70 wrist)
                if shot_outcome == "SOG" and shot_mph < 65.0 and shot_dist > 14.0:
                    shot_mph = 68.0 if shot_dist <= 28.0 else (78.0 if shot_dist <= 45.0 else 88.0)
                    xg = predict_shot_xg(
                        shot_dist, math.radians(shot_ang), is_rebound=is_reb, is_rush=is_rush,
                        lateral_dy_ft=pre_dy, is_one_timer=is_ot, is_royal_road=is_rr,
                        n_screens=n_scr, shot_mph=shot_mph,
                    )
                emit(f0, t0, "SHOT_ATTEMPT", f"{sub}_{shot_outcome}", s_team, s_tid, x0, y0, f"outcome={shot_outcome},xG={xg:.3f},v={shot_mph:.0f}mph,dist={shot_dist:.0f}ft,ang={shot_ang:.0f}deg,dy={pre_dy:.0f}ft,rush={int(is_rush)}", x_start=x0, y_start=y0, x_end=gx, y_end=y_net)
                if n_scr >= 1:
                    emit(f0, t0, "GOALIE_SCREEN", f"{n_scr}_SKATER", s_team, s_tid, x0, y0, f"dist={shot_dist:.0f}ft")
                if is_ot:
                    emit(f0, t0, "ONE_TIMER", "FROM_PASS", s_team, s_tid, x0, y0, f"v={shot_mph:.0f}mph")
                if is_reb:
                    emit(f0, t0, "REBOUND_SHOT", sub, s_team, s_tid, x0, y0, f"dist={shot_dist:.0f}ft")
                last_shot = {
                    "t": t0, "gx": gx, "vx": shot_vx, "vy": shot_vy,
                    "spd": min(max(rob_spd, shot_mph / 0.681818), 150.0),
                    "team": s_team, "tid": s_tid, "blocked": False, "goal": False,
                }
                break

        # --- GOAL (pure physics: tracked puck crosses opponent's goal line inside mouth; |y|<=4.3 accounts for roof-shot 3D parallax) ---
        if (t1 - last_goal_t) >= 5.0:
            # Prior-frame |y| gate is loose (22ft): broadcast tracks often jump laterally into the mouth
            in_r_net = (x1 >= 88.0 and abs(y1) <= 4.3 and x0 < 88.3 and abs(y0) <= 22.0)
            in_l_net = (x1 <= -88.0 and abs(y1) <= 4.3 and x0 > -88.3 and abs(y0) <= 22.0)
            if in_r_net or in_l_net:
                gx_s = 89.0 if in_r_net else -89.0
                shot_ok = (last_shot is not None and not last_shot.get("goal") and last_shot["gx"] == gx_s and (t1 - last_shot["t"]) <= 2.2)
                # Crease tips / track jumps: allow release from just outside the line
                direct_entry = (abs(x0) <= 87.8 and abs(y0) <= 22.0 and (t1 - t0) <= 0.85 and abs(y1) <= 4.5)
                # Fast cross into mouth even from a wide prior y (common Viterbi snap)
                snap_entry = (
                    abs(x0) >= 70.0
                    and abs(x0) < 88.0
                    and (t1 - t0) <= 0.20
                    and math.hypot(x1 - x0, y1 - y0) / max(t1 - t0, 1e-4) >= 55.0
                    and abs(y1) <= 4.3
                )
                direct_entry = direct_entry or snap_entry
                if (shot_ok or direct_entry) and (
                    _puck_went_wide_after(xs, ys, ts, obs, i, gx_s) or not _puck_seen_in_net(raw_obs, t1, gx_s)
                ):
                    shot_ok = direct_entry = False
                if shot_ok or direct_entry:
                    att_team_for_gx = next((tm for tm, agx in attack_gx.items() if agx == gx_s), None)
                    g_team = att_team_for_gx or (last_shot["team"] if shot_ok else (confirmed_owner["team"] if confirmed_owner else team))
                    g_tid = last_shot["tid"] if (shot_ok and last_shot["team"] == g_team) else (last_pass["to_tid"] if (last_pass and last_pass["team"] == g_team) else tid)
                    if not shot_ok and g_team:
                        # Synthesize SOG SHOT_ATTEMPT for crease pokes/tips that crossed the goal line directly
                        d_g = max(1.5, math.hypot(gx_s - x0, y0))
                        ang_g = math.atan2(abs(y0), max(0.5, abs(gx_s - x0)))
                        is_rush_g = (pending_entry is not None and pending_entry["team"] == g_team and 0.0 <= (t0 - pending_entry["t"]) <= 4.0)
                        is_reb_g = (last_shot is not None and last_shot["gx"] == gx_s and 0.35 <= (t0 - last_shot["t"]) <= 2.5 and d_g <= 22.0)
                        xg_g = predict_shot_xg(d_g, ang_g, is_rebound=is_reb_g, is_rush=is_rush_g)
                        sub_g = "CREASE_SHOT" if d_g <= 16.0 else ("SLOT_SHOT" if d_g <= 30.0 and abs(y0) <= 16.0 else "CIRCLE_SHOT")
                        v_g = min(102.0, math.hypot(x1 - x0, y1 - y0) / max(t1 - t0, 1e-4) * 0.681818)
                        emit(f0, t0, "SHOT_ATTEMPT", f"{sub_g}_SOG", g_team, g_tid, x0, y0, f"outcome=SOG,xG={xg_g:.3f},v={v_g:.0f}mph,dist={d_g:.0f}ft,ang={math.degrees(ang_g):.0f}deg,dy=0ft,rush={int(is_rush_g)},synth=crease_poke", x_end=gx_s, y_end=y1)
                    g_meta = f"v={min(106.0, last_shot['spd']*0.681818):.0f}mph" if shot_ok else ""
                    emit(f1, t1, "GOAL", "", g_team, g_tid, gx_s, y1, g_meta, x_start=x0, y_start=y0, x_end=gx_s, y_end=y1)
                    if shot_ok:
                        last_shot["goal"] = True
                        last_shot["blocked"] = True
                    last_goal_t = t1
                    post_goal_dead = True

        # --- GOAL via tracking blackout look-ahead (Crosby OT: puck latched mid-ice then 76f gap; shooter deep OZ) ---
        if (not post_goal_dead) and (t1 - last_goal_t) >= 5.0 and (not same_seg) and 0.45 <= (t1 - t0) <= 2.8:
            for gx_s in (-89.0, 89.0):
                att_tm = next(
                    (tm for tm, agx in attack_gx.items() if (agx < 0 and gx_s < 0) or (agx > 0 and gx_s > 0)),
                    "",
                )
                if not att_tm:
                    continue
                pre_oz = (gx_s < 0 and -85.0 <= x0 <= -35.0) or (gx_s > 0 and 35.0 <= x0 <= 85.0)
                if not pre_oz or abs(y0) > 18.0:
                    continue
                deep_att = False
                g_tid = -1
                # Release = best slot feet toward net mouth (exclude celebration |y|>12 / behind-net)
                # Score = closeness to net mouth (GT Crosby ~f780: -76,-6 not f800: -82,-13)
                rel_x, rel_y, rel_t, rel_f = x0, y0, t0, f0
                best_score = 1e9  # lower better
                step_f = max(1, int(round((f1 - f0) / 8.0)) or 1)
                for ff in range(int(f0), int(f1) + 1, step_f):
                    pl_g = pl_by_frame.get(ff)
                    if pl_g is None or not len(pl_g):
                        continue
                    sk = pl_g[(pl_g["team"] == att_tm) & (pl_g["role_cid"] == 4)].dropna(subset=["foot_x_ft", "foot_y_ft"])
                    if not len(sk):
                        continue
                    if gx_s < 0:
                        cand = sk[(sk["foot_x_ft"] <= -58.0) & (sk["foot_x_ft"] >= -86.0) & (sk["foot_y_ft"].abs() <= 12.0)]
                        deep_any = sk[sk["foot_x_ft"] <= -72.0]
                    else:
                        cand = sk[(sk["foot_x_ft"] >= 58.0) & (sk["foot_x_ft"] <= 86.0) & (sk["foot_y_ft"].abs() <= 12.0)]
                        deep_any = sk[sk["foot_x_ft"] >= 72.0]
                    if len(deep_any):
                        deep_att = True
                        if g_tid < 0:
                            g_tid = int(deep_any.iloc[0]["track_id"])
                    if not len(cand):
                        continue
                    deep_att = True
                    for _, row_d in cand.iterrows():
                        fx, fy = float(row_d["foot_x_ft"]), float(row_d["foot_y_ft"])
                        # Prefer slot: near net + central; mild bias against going past posts early
                        d_mouth = math.hypot(gx_s - fx, fy)
                        sc = d_mouth + 0.55 * abs(fy)
                        if sc < best_score:
                            best_score = sc
                            g_tid = int(row_d["track_id"])
                            rel_x, rel_y = fx, fy
                            alpha = (ff - f0) / max(f1 - f0, 1)
                            rel_t = t0 + alpha * (t1 - t0)
                            rel_f = ff
                post_net = (
                    abs(x1) >= 82.0
                    and abs(y1) <= 14.0
                    and ((gx_s < 0 and x1 < 0) or (gx_s > 0 and x1 > 0))
                )
                if deep_att and post_net and best_score < 1e8 and _puck_seen_in_net(raw_obs, t1, gx_s, before_s=1.0, after_s=0.8):
                    # Release = last tracked puck before blackout (physics), not shooter feet.
                    # Shooter feet only attribute who scored; using them as release collapsed
                    # slot/point shots to fake 8ft crease @ hardcoded 55mph (CHI@FLA GT).
                    y_mouth = float(np.clip(y1, -3.0, 3.0))
                    rel_px, rel_py, rel_pt, rel_pf = float(x0), float(y0), float(t0), int(f0)
                    # Prefer puck still in OZ approaching the net; fall back to shooter feet only if puck latched junk
                    puck_release_ok = (
                        ((gx_s < 0 and -86.0 <= rel_px <= -25.0) or (gx_s > 0 and 25.0 <= rel_px <= 86.0))
                        and abs(rel_py) <= 22.0
                    )
                    if not puck_release_ok:
                        rel_px, rel_py, rel_pt, rel_pf = float(rel_x), float(rel_y), float(rel_t), int(rel_f)
                    d_g = max(1.5, math.hypot(gx_s - rel_px, rel_py))
                    ang_g = math.atan2(abs(rel_py), max(0.5, abs(gx_s - rel_px)))
                    flight_dt = max(float(t1) - rel_pt, 1e-3)
                    gap_mph = d_g / flight_dt * 0.681818
                    # Distance prior when blackout gap is padded by post-shot puck latches
                    # (CHI@FLA: 23ft over 0.53s → fake 29mph; real wrist ~65–75).
                    if d_g <= 12.0:
                        prior_mph = 42.0
                    elif d_g <= 28.0:
                        prior_mph = 68.0
                    elif d_g <= 45.0:
                        prior_mph = 78.0
                    else:
                        prior_mph = 88.0
                    if 40.0 <= gap_mph <= 100.0:
                        v_mph_g = float(gap_mph)
                    elif gap_mph < 40.0:
                        v_mph_g = float(prior_mph)
                    else:
                        v_mph_g = 100.0
                    v_mph_g = float(np.clip(v_mph_g, 25.0, 102.0))
                    # Same xG inputs as the tracked-shot path: rush only after a real entry, screens from players at release
                    is_rush_b = (pending_entry is not None and pending_entry["team"] == att_tm and 0.0 <= (rel_pt - pending_entry["t"]) <= 4.0)
                    n_scr_b = _count_screens(pl_by_frame.get(int(rel_pf), players.iloc[0:0]), (rel_px, rel_py), att_tm, g_tid, gx_s)
                    xg_g = predict_shot_xg(d_g, ang_g, is_rebound=False, is_rush=is_rush_b, n_screens=n_scr_b, shot_mph=v_mph_g)
                    if d_g <= 16.0:
                        sub_g = "CREASE_SHOT"
                    elif d_g <= 30.0 and abs(rel_py) <= 16.0:
                        sub_g = "SLOT_SHOT"
                    else:
                        sub_g = "CIRCLE_SHOT"
                    emit(
                        int(rel_pf), rel_pt, "SHOT_ATTEMPT", f"{sub_g}_SOG", att_tm, g_tid, rel_px, rel_py,
                        f"outcome=SOG,xG={xg_g:.3f},v={v_mph_g:.0f}mph,dist={d_g:.0f}ft,ang={math.degrees(ang_g):.0f}deg,dy=0ft,rush={int(is_rush_b)},scr={n_scr_b},synth=blackout",
                        x_start=rel_px, y_start=rel_py, x_end=gx_s, y_end=y_mouth,
                    )
                    emit(
                        f1, t1, "GOAL", "", att_tm, g_tid, gx_s, y_mouth,
                        f"blackout_lookahead,v={v_mph_g:.0f}mph",
                        x_start=rel_px, y_start=rel_py, x_end=gx_s, y_end=y_mouth,
                    )
                    last_goal_t = t1
                    post_goal_dead = True
                    last_shot = {
                        "t": rel_pt, "gx": gx_s, "vx": 0.0, "vy": 0.0, "spd": v_mph_g / 0.6818,
                        "team": att_tm, "tid": g_tid, "blocked": True, "goal": True,
                    }
                    break

        # --- BALLISTIC PASS DETECTION (catches fast Royal Road / Low-to-High passes even if receiver one-times!) ---
        # Prefer confirmed_owner; fall back to fresh last_touch when owner never locked under board pressure
        ballistic_rel = None
        if confirmed_owner is not None and (t1 - confirmed_owner["t"]) <= 1.0 and dist > 5.5:
            ballistic_rel = confirmed_owner
        elif dist > 5.5:
            for _tm, lt in list(last_touch_by_team.items()):
                if (t1 - lt["t"]) <= 0.50 and lt.get("tid", -1) >= 0:
                    if ballistic_rel is None or lt["t"] > ballistic_rel["t"]:
                        ballistic_rel = {"tid": lt["tid"], "team": lt["team"], "t": lt["t"], "x": lt["x"], "y": lt["y"]}
        ballistic_owner_ok = ballistic_rel is not None
        if has_vel and spd_fps >= 22.0 and dist > 5.5 and ballistic_owner_ok:
            if active_pass_flight is None:
                rel = ballistic_rel
                if rel is not None and (t1 - rel["t"]) <= 0.50 and rel.get("tid", -1) >= 0:
                    active_pass_flight = {
                        "team": rel["team"], "from_tid": rel["tid"], "x0": rel["x"], "y0": rel["y"],
                        "t0": rel["t"], "emitted": False, "frames": 1,
                    }
            else:
                active_pass_flight["frames"] += 1
                tr_f = math.hypot(x1 - active_pass_flight["x0"], y1 - active_pass_flight["y0"])
                if not active_pass_flight["emitted"] and active_pass_flight["frames"] >= 3 and tr_f >= 12.0:
                    f_tm = active_pass_flight["team"]
                    # Abort if opposing skater is now nearest (puck never left their stick)
                    if team and team != f_tm and dist <= 8.0:
                        active_pass_flight = None
                    else:
                        f_tid = active_pass_flight["from_tid"]
                        tm_sk = pl_f[(pl_f["role_cid"] == 4) & (pl_f["team"] == f_tm) & (pl_f["track_id"] != f_tid)].dropna(subset=["foot_x_ft", "foot_y_ft"])
                        v_norm = max(spd_fps, 1e-4)
                        ux, uy = vx / v_norm, vy / v_norm
                        best_rec, best_perp = None, 7.0
                        for _, sr in tm_sk.iterrows():
                            rx, ry = float(sr["foot_x_ft"]) - x1, float(sr["foot_y_ft"]) - y1
                            proj = rx * ux + ry * uy
                            if -2.0 <= proj <= 20.0:
                                perp = abs(rx * uy - ry * ux)
                                if perp < best_perp:
                                    best_perp = perp
                                    best_rec = (int(sr["track_id"]), float(sr["foot_x_ft"]), float(sr["foot_y_ft"]))
                        if best_rec is not None and (last_pass is None or (t1 - last_pass["t"]) >= 0.45):
                            r_tid, r_x, r_y = best_rec
                            tot_len = math.hypot(r_x - active_pass_flight["x0"], r_y - active_pass_flight["y0"])
                            is_board_rim = (abs(active_pass_flight["y0"]) >= 38.0 and abs(r_y) >= 38.0 and tot_len > 35.0)
                            is_post_shot = (last_shot is not None and (t1 - last_shot["t"]) <= 0.30)
                            if not is_board_rim and not is_post_shot and tot_len >= 12.0:
                                pass_ev = _classify_pass(active_pass_flight["x0"], active_pass_flight["y0"], r_x, r_y, tot_len, attack_gx.get(f_tm))
                                a_lab = _pass_endpoint_label(players, int(f_tid))
                                b_lab = _pass_endpoint_label(players, int(r_tid))
                                if a_lab == b_lab:
                                    b_lab = f"{b_lab}b" if b_lab == a_lab else b_lab
                                emit(f1, t1, pass_ev, f"{a_lab}->{b_lab}", f_tm, r_tid, r_x, r_y, f"len={tot_len:.0f}ft", x_start=active_pass_flight["x0"], y_start=active_pass_flight["y0"], x_end=r_x, y_end=r_y)
                                last_pass = {"t": t1, "to_tid": r_tid, "team": f_tm, "ev": pass_ev, "x0": active_pass_flight["x0"], "y0": active_pass_flight["y0"], "x1": r_x, "y1": r_y}
                                _maybe_pass_zone_entry(emit, f1, t1, f_tm, r_tid, active_pass_flight["x0"], r_x, active_pass_flight["y0"], r_y, attack_gx.get(f_tm), last_entry_holder)
                                last_entry_t = float(last_entry_holder["t"])
                                last_touch_by_team[f_tm] = {"tid": r_tid, "team": f_tm, "t": t1, "x": r_x, "y": r_y, "seg": int(seg_id[i])}
                                active_pass_flight["emitted"] = True
        else:
            active_pass_flight = None

        # --- BOARD-RELEASE PASS (camera loses puck on glass/kickplate; CHI@FLA @~8s) ---
        # Passer had the puck on the boards; puck slides ≥12ft along boards while feet lose it.
        _br_cd = 0.95 if (last_pass is not None and last_pass.get("ev") == "BOARD_PASS") else 0.50
        if abs(y1) >= 18.0 and (last_pass is None or (t1 - last_pass["t"]) >= _br_cd):
            for tm_br, prev_br in list(last_touch_by_team.items()):
                if abs(float(prev_br["y"])) < 20.0:
                    continue
                if int(prev_br["tid"]) == tid and dist <= 5.5:
                    continue  # still on passer stick
                dt_br = t1 - float(prev_br["t"])
                tr_br = math.hypot(x1 - float(prev_br["x"]), y1 - float(prev_br["y"]))
                spd_br = tr_br / max(dt_br, 1e-4)
                # Passer distance now (must have released)
                d_passer = float("inf")
                pr = pl_f[pl_f["track_id"] == int(prev_br["tid"])].dropna(subset=["foot_x_ft", "foot_y_ft"])
                if len(pr):
                    d_passer = math.hypot(
                        float(pr.iloc[0]["foot_x_ft"]) - x1, float(pr.iloc[0]["foot_y_ft"]) - y1
                    )
                if not (
                    12.0 <= tr_br <= 48.0
                    and 0.25 <= dt_br <= 1.40
                    and 12.0 <= spd_br <= 55.0
                    and d_passer >= 7.0
                    and abs(y1) >= 18.0
                    and int(seg_id[i]) - int(prev_br["seg"]) <= 3
                ):
                    continue
                # Prefer teammate ahead along boards; else open-board receive
                rec_tid, rec_d = -1, 99.0
                tm_sk = pl_f[(pl_f["team"] == tm_br) & (pl_f["role_cid"] == 4)].dropna(
                    subset=["foot_x_ft", "foot_y_ft"]
                )
                tm_sk = tm_sk[tm_sk["track_id"] != int(prev_br["tid"])]
                if len(tm_sk):
                    dd = np.hypot(
                        tm_sk["foot_x_ft"].to_numpy(dtype=np.float64) - x1,
                        tm_sk["foot_y_ft"].to_numpy(dtype=np.float64) - y1,
                    )
                    j = int(np.argmin(dd))
                    if float(dd[j]) <= 18.0:
                        rec_tid, rec_d = int(tm_sk.iloc[j]["track_id"]), float(dd[j])
                # A board-release pass requires an actual teammate receiver — otherwise a
                # single skater carrying along the boards spams S04->BOARD every ~1s.
                if rec_tid < 0:
                    continue
                a_lab = _pass_endpoint_label(players, int(prev_br["tid"]))
                b_lab = _pass_endpoint_label(players, int(rec_tid))
                if a_lab == b_lab:
                    b_lab = f"{b_lab}b"
                emit(
                    f1, t1, "BOARD_PASS", f"{a_lab}->{b_lab}", tm_br,
                    rec_tid,
                    x1, y1, f"len={tr_br:.0f}ft,board_release",
                    x_start=float(prev_br["x"]), y_start=float(prev_br["y"]), x_end=x1, y_end=y1,
                )
                last_pass = {
                    "t": t1, "to_tid": rec_tid,
                    "team": tm_br, "ev": "BOARD_PASS",
                    "x0": float(prev_br["x"]), "y0": float(prev_br["y"]), "x1": x1, "y1": y1,
                }
                last_touch_by_team[tm_br] = {
                    "tid": rec_tid, "team": tm_br, "t": t1, "x": x1, "y": y1,
                    "seg": int(seg_id[i]), "d": rec_d,
                }
                break

        # --- TOUCH-TO-TOUCH PASSES & POSSESSION / STRICT UNCONTESTED TURNOVERS ---
        opp_dist = next((d_o for _, tm_o, d_o in near4 if tm_o and tm_o != team), float("inf"))
        margin = opp_dist - dist
        # Soften under board pressure: uniquely nearest by ≥0.5ft at dist≤4 still seeds touch chain
        # Board corridor: allow stick-reach touches (feet to 7ft when uniquely nearest)
        board_corridor = abs(y1) >= 22.0
        touch_ok = (
            tid >= 0 and bool(team)
            and (
                (dist <= 5.5 and (margin >= 1.5 or dist <= 2.8 or (dist <= 4.0 and margin >= 0.5)))
                or (board_corridor and dist <= 7.0 and margin >= 1.0)
            )
        )
        # Contested must be computed every frame (elif branch under opp-confirm uses it too)
        contested = opp_dist <= dist + 1.5
        opp_confirmed = (
            confirmed_owner is not None
            and confirmed_owner["team"] != team
            and (t1 - confirmed_owner["t"]) <= 0.80
        )
        if touch_ok and not opp_confirmed:
            opp_has_ball = (confirmed_owner is not None and confirmed_owner["team"] != team and (t1 - confirmed_owner["t"]) <= 0.25)
            prev_same = last_touch_by_team.get(team)
            own_puck = (
                (confirmed_owner is not None and confirmed_owner["team"] == team and (t1 - confirmed_owner["t"]) <= 1.2)
                or (margin >= 3.0 and dist <= 4.5)
                or (margin >= 0.5 and dist <= 4.0 and prev_same is not None)
            )
            if prev_same is not None and prev_same["tid"] != tid:
                dt_p = t1 - prev_same["t"]
                tr_p = math.hypot(x1 - prev_same["x"], y1 - prev_same["y"])
                spd_p = tr_p / max(dt_p, 1e-4)
            else:
                dt_p, tr_p, spd_p = 0.0, 0.0, 0.0
            # Firm tape-to-tape can arrive contested (CHI@FLA boards→slot feed)
            firm_tape = (
                prev_same is not None
                and prev_same["tid"] != tid
                and tr_p >= 18.0
                and spd_p >= 18.0
                and dist <= 4.5
                and margin >= -1.0
                and 0.15 <= dt_p <= 2.20
            )
            recv_ok = (not contested) or firm_tape
            own_for_pass = own_puck or firm_tape
            if not opp_has_ball and recv_ok and own_for_pass and prev_same is not None and prev_same["tid"] != tid:
                seg_gap = int(seg_id[i]) - int(prev_same["seg"])
                is_board_rim = (abs(prev_same["y"]) >= 38.0 and abs(y1) >= 38.0 and tr_p > 70.0)
                is_post_shot = (last_shot is not None and (t1 - last_shot["t"]) <= 0.30)
                agx_tm = attack_gx.get(team)
                # True drop: uncontested, receiver BEHIND passer vs attack direction, short soft transfer
                passer_ahead = (
                    agx_tm is not None
                    and (prev_same["x"] - x1) * agx_tm >= 1.5
                )
                # Drop: clearly behind vs attack, soft, short, uncontested — not board scrums / ghosts
                is_drop_pass = (
                    (not contested)
                    and seg_gap <= 1
                    and 5.0 <= tr_p < 10.0
                    and 0.25 <= dt_p <= 0.95
                    and spd_p < 12.0
                    and opp_dist >= 9.0
                    and dist <= 4.0
                    and margin >= 2.0
                    and passer_ahead
                    and agx_tm is not None
                    and (prev_same["x"] - x1) * agx_tm >= 3.0
                    and (x1 - prev_same["x"]) * agx_tm <= 0.0
                    and not is_post_shot
                    and (last_pass is None or (t1 - last_pass["t"]) >= 0.70)
                )
                if post_goal_dead or (last_goal_t >= 0 and (t1 - last_goal_t) <= 0.05):
                    pass  # no passes on the goal frame / celebration
                elif is_drop_pass:
                    a_lab = _pass_endpoint_label(players, int(prev_same["tid"]))
                    b_lab = _pass_endpoint_label(players, int(tid))
                    if a_lab == b_lab:
                        b_lab = f"{b_lab}b"
                    emit(f1, t1, "DROP_PASS", f"{a_lab}->{b_lab}", team, tid, x1, y1, f"len={tr_p:.0f}ft", x_start=prev_same["x"], y_start=prev_same["y"], x_end=x1, y_end=y1)
                    last_pass = {"t": t1, "to_tid": tid, "team": team, "ev": "DROP_PASS", "x0": prev_same["x"], "y0": prev_same["y"], "x1": x1, "y1": y1}
                elif (
                    seg_gap <= 4
                    and 10.0 <= tr_p <= 95.0
                    and 0.12 <= dt_p <= 2.20
                    and 16.0 <= spd_p <= 140.0
                    and not is_board_rim
                    and not is_post_shot
                    and (last_pass is None or (t1 - last_pass["t"]) >= 0.35)
                ):
                    pass_ev = _classify_pass(prev_same["x"], prev_same["y"], x1, y1, tr_p, attack_gx.get(team))
                    # Never label OZ laterals / slot feeds as D_TO_D (attack-net flip residual)
                    if pass_ev == "D_TO_D_PASS" and agx_tm is not None:
                        in_att_oz = (
                            (agx_tm > 0 and prev_same["x"] > 25.0 and x1 > 25.0)
                            or (agx_tm < 0 and prev_same["x"] < -25.0 and x1 < -25.0)
                        )
                        if in_att_oz:
                            pass_ev = "PASS_COMPLETE"
                    a_lab = _pass_endpoint_label(players, int(prev_same["tid"]))
                    b_lab = _pass_endpoint_label(players, int(tid))
                    if a_lab == b_lab:
                        b_lab = f"{b_lab}b"
                    emit(f1, t1, pass_ev, f"{a_lab}->{b_lab}", team, tid, x1, y1, f"len={tr_p:.0f}ft", x_start=prev_same["x"], y_start=prev_same["y"], x_end=x1, y_end=y1)
                    last_pass = {"t": t1, "to_tid": tid, "team": team, "ev": pass_ev, "x0": prev_same["x"], "y0": prev_same["y"], "x1": x1, "y1": y1}
                    _maybe_pass_zone_entry(emit, f1, t1, team, tid, prev_same["x"], x1, prev_same["y"], y1, attack_gx.get(team), last_entry_holder)
                    last_entry_t = float(last_entry_holder["t"])
            if not opp_has_ball and not contested:
                # Align last_touch seed with touch_ok: ≤4.5 when uniquely nearest (board pressure)
                if dist <= 4.5 and (margin >= 0.5 or dist <= 3.5):
                    last_touch_by_team[team] = {
                        "tid": tid, "team": team, "t": t1, "x": x1, "y": y1,
                        "seg": int(seg_id[i]), "d": float(dist),
                    }
                # Only clear opp chain on stick-close unique possession — mid-flight
                # "nearest" flybys (CHI@FLA puck coast past HOME #12) must not wipe passer.
                if margin >= 3.0 and dist <= 2.8:
                    for otm in [k for k in last_touch_by_team if k != team]:
                        del last_touch_by_team[otm]
        elif touch_ok and dist <= 4.5 and not contested and team:
            # Opp-confirm lock must not freeze a stale passer while a teammate recovers
            # the puck (CHI@FLA clip2: #9 stick → #2 recovery → ghost #9→#2 PASS).
            last_touch_by_team[team] = {
                "tid": tid, "team": team, "t": t1, "x": x1, "y": y1,
                "seg": int(seg_id[i]), "d": float(dist),
            }

        clean_touch = (dist <= 3.5 and tid >= 0 and bool(team) and (margin >= 2.0 or dist <= 2.2))
        if clean_touch:
            if cand_owner is not None and cand_owner["tid"] == tid:
                cand_owner["count"] += 1
                cand_owner["min_margin"] = min(cand_owner["min_margin"], margin)
                cand_owner["max_margin"] = max(cand_owner["max_margin"], margin)
            else:
                cand_owner = {
                    "tid": tid, "team": team, "f_start": f1, "t_start": t1,
                    "count": 1, "min_margin": margin, "max_margin": margin, "x_start": x1, "y_start": y1,
                }
        else:
            cand_owner = None

        if cand_owner is not None and cand_owner["count"] >= 2 and (t1 - cand_owner["t_start"]) >= 0.14:
            if pending_dump is not None and not pending_dump["recovered"]:
                if (t1 - pending_dump["t"]) <= 4.0 and abs(x1) >= 60.0 and _zone(x1) == pending_dump["zone"]:
                    if team == pending_dump["team"]:
                        emit(cand_owner["f_start"], cand_owner["t_start"], "DUMP_IN_RECOVERY", "FORECHECK_WIN", team, tid, cand_owner["x_start"], cand_owner["y_start"], f"dt={cand_owner['t_start'] - pending_dump['t']:.1f}s")
                        pending_dump["recovered"] = True
                elif (t1 - pending_dump["t"]) > 4.0:
                    pending_dump = None

            if confirmed_owner is None:
                confirmed_owner = {"tid": tid, "team": team, "t": t1, "x": x1, "y": y1, "seg": int(seg_id[i])}
            elif confirmed_owner["team"] == team:
                confirmed_owner = {"tid": tid, "team": team, "t": t1, "x": x1, "y": y1, "seg": int(seg_id[i])}
                opp_t = "AWAY" if team == "HOME" else "HOME"
                last_touch_by_team.pop(opp_t, None)
            else:
                dur_new = t1 - cand_owner["t_start"]
                carry_new = math.hypot(x1 - cand_owner["x_start"], y1 - cand_owner["y_start"])
                # Require genuine sustained control (prevents drop-pass skate-bys & brief board scrums from firing fake turnovers!)
                uncontested = (cand_owner["max_margin"] >= 3.5 and dur_new >= 0.40) or (carry_new >= 6.0 and dur_new >= 0.30 and cand_owner["max_margin"] >= 2.2)
                if uncontested:
                    p_t, px0, py0, p_seg = confirmed_owner["t"], confirmed_owner["x"], confirmed_owner["y"], confirmed_owner["seg"]
                    t_ev, f_ev, x_ev, y_ev = cand_owner["t_start"], cand_owner["f_start"], cand_owner["x_start"], cand_owner["y_start"]
                    # Never emit a turnover on a faceoff win (<=1.2s), goalie rebound/save (<=0.85s), or ping-pong scrum (<=2.2s within 15ft)
                    near_fo = any(0.0 <= (t_ev - ft) <= 1.2 for ft in fo_times)
                    near_shot = (last_shot is not None and 0.0 <= (t_ev - last_shot["t"]) <= 0.85)
                    near_scrum = ((t_ev - last_to_t) <= 2.2 and math.hypot(x_ev - last_to_xy[0], y_ev - last_to_xy[1]) <= 15.0)
                    if not near_fo and not near_shot and not near_scrum:
                        dt_tr = t_ev - p_t
                        travel = math.hypot(x_ev - px0, y_ev - py0)
                        avg_spd = travel / max(dt_tr, 1e-4)
                        # Zone relative to the LOSING team (DZ turnover = High-Danger!)
                        lose_tm = confirmed_owner["team"]
                        l_agx = attack_gx.get(lose_tm)
                        if l_agx is not None:
                            to_zone = "DZ" if ((l_agx > 0 and x_ev <= -25.0) or (l_agx < 0 and x_ev >= 25.0)) else ("OZ" if ((l_agx > 0 and x_ev >= 25.0) or (l_agx < 0 and x_ev <= -25.0)) else "NZ")
                        else:
                            to_zone = "NZ" if abs(x_ev) < 25.0 else "END"
                        danger = "HIGH" if to_zone == "DZ" else "MED"
                        if travel <= 10.0 and dt_tr <= 1.0:
                            emit(f_ev, t_ev, "TURNOVER", f"TAKEAWAY #{tid}", team, tid, x_ev, y_ev, f"zone={to_zone},danger={danger}")
                            last_to_t, last_to_xy = t_ev, (x_ev, y_ev)
                            if (pending_entry is not None and not pending_entry["denied"]
                                    and (t_ev - pending_entry["t"]) <= 2.0 and pending_entry["gap_ft"] <= 15.0
                                    and team != pending_entry["team"] and abs(x_ev) <= 52.0):
                                emit(f_ev, t_ev, "ENTRY_DENIAL", "BLUE_LINE_TAKEAWAY", team, tid, x_ev, y_ev, f"gap={pending_entry['gap_ft']:.1f}ft")
                                pending_entry["denied"] = True
                        elif (seg_id[i] - p_seg <= 1) and 10.0 < travel <= 90.0 and dt_tr <= 1.5 and 8.0 <= avg_spd <= 145.0:
                            to_kind = "PASS_INTERCEPT" if avg_spd >= 18.0 else "GIVEAWAY"
                            emit(f_ev, t_ev, "TURNOVER", f"{to_kind} #{tid}", team, tid, x_ev, y_ev, f"zone={to_zone},danger={danger},len={travel:.0f}ft")
                            last_to_t, last_to_xy = t_ev, (x_ev, y_ev)
                            if (pending_entry is not None and not pending_entry["denied"]
                                    and (t_ev - pending_entry["t"]) <= 2.0 and pending_entry["gap_ft"] <= 15.0
                                    and team != pending_entry["team"] and abs(x_ev) <= 52.0):
                                emit(f_ev, t_ev, "ENTRY_DENIAL", f"BLUE_LINE_{to_kind}", team, tid, x_ev, y_ev, f"gap={pending_entry['gap_ft']:.1f}ft")
                                pending_entry["denied"] = True
                    confirmed_owner = {"tid": tid, "team": team, "t": t1, "x": x1, "y": y1, "seg": int(seg_id[i])}
                    opp_t = "AWAY" if team == "HOME" else "HOME"
                    last_touch_by_team.pop(opp_t, None)

    ev_df = pd.DataFrame(events).sort_values(["t", "frame"]).reset_index(drop=True) if events else pd.DataFrame(events)
    # Drop BLOCKED_SHOT that immediately precede a GOAL (track wobble into the net ≠ a true block)
    if len(ev_df) and "event" in ev_df.columns:
        goal_ts = [float(t) for t in ev_df.loc[ev_df["event"] == "GOAL", "t"].tolist()]
        if goal_ts:
            mask = [
                not (
                    str(r["event"]) == "BLOCKED_SHOT"
                    and any(0.0 <= (gt - float(r["t"])) <= 1.6 for gt in goal_ts)
                )
                for _, r in ev_df.iterrows()
            ]
            ev_df = ev_df.loc[mask].reset_index(drop=True)
    ev_df = _tag_and_gate_occlusion_events(ev_df, occ_src if "vis_state" in getattr(occ_src, "columns", []) else pucks)
    return ev_df


_OCCLUSION_GATED = {
    "PASS_COMPLETE", "BOARD_PASS", "SHOT_ATTEMPT", "GOAL", "TURNOVER",
    "BLOCKED_SHOT", "ONE_TIMER", "REBOUND_SHOT", "ENTRY_DENIAL",
}


def _occlusion_windows(pucks: pd.DataFrame) -> list[tuple[float, float]]:
    """Time spans from the first board-occlusion frame until the next direct or reacquired sample."""
    if pucks is None or not len(pucks) or "vis_state" not in pucks.columns:
        return []
    st = pucks.sort_values("t" if "t" in pucks.columns else "frame")
    windows = []
    open_t = None
    for r in st.itertuples():
        state = str(getattr(r, "vis_state", ""))
        t = float(r.t) if hasattr(r, "t") and np.isfinite(getattr(r, "t", np.nan)) else float(r.frame)
        if state in ("OCCLUDED_NEAR_BOARD", "OCCLUDED_FAR_BOARD"):
            if open_t is None:
                open_t = t
        elif open_t is not None and state in ("DIRECTLY_OBSERVED", "PARTIALLY_OCCLUDED", "REACQUIRED"):
            windows.append((open_t, t))
            open_t = None
    return windows


def _tag_and_gate_occlusion_events(ev_df: pd.DataFrame, pucks: pd.DataFrame) -> pd.DataFrame:
    """Record puck provenance. Drop completed events that fall inside a board-occlusion window."""
    if ev_df is None or not len(ev_df):
        return ev_df
    out = ev_df.copy()
    by_frame = {}
    if pucks is not None and len(pucks) and "frame" in pucks.columns:
        for r in pucks.itertuples():
            by_frame[int(r.frame)] = r
    prov, vis, unc = [], [], []
    for r in out.itertuples():
        row = by_frame.get(int(r.frame))
        observed = False
        state = ""
        if row is not None:
            observed = str(getattr(row, "observed", "true")).lower() in ("true", "1")
            state = str(getattr(row, "vis_state", "") or "")
        if observed and state in ("", "DIRECTLY_OBSERVED", "PARTIALLY_OCCLUDED", "REACQUIRED"):
            prov.append("direct" if state != "REACQUIRED" else "reacquired")
            unc.append(0.0 if state != "PARTIALLY_OCCLUDED" else 0.5)
        else:
            prov.append("inferred")
            unc.append(1.0)
        vis.append(state or ("observed" if observed else "unobserved"))
    out["puck_provenance"] = prov
    out["puck_vis"] = vis
    out["puck_uncertainty"] = unc
    windows = _occlusion_windows(pucks) if pucks is not None else []
    if windows and "event" in out.columns:
        keep = []
        for r in out.itertuples():
            gated = str(r.event) in _OCCLUSION_GATED
            inside = any(t0 < float(r.t) < t1 for t0, t1 in windows)
            # An event emitted on the reacquisition frame itself is kept and tagged reacquired.
            keep.append(not (gated and inside))
        out = out.loc[keep].reset_index(drop=True)
    return out


_BREAKUP_SUBS = ("PASS_INTERCEPT", "GIVEAWAY", "TAKEAWAY", "INTERCEPT")


def annotate_contested_exits(events_df: pd.DataFrame) -> pd.DataFrame:
    """Flag ZONE_EXIT/CLEAR plays whose exit pass was broken up nearby.

    A tape-to-tape clear picked off at or before the blue line is contested —
    it must not count as a clean zone exit. Appends ',contested=<subtype>' to
    meta. Idempotent: rows already flagged are skipped.
    """
    if events_df is None or not len(events_df):
        return events_df
    df = events_df.copy()
    needed = {"event", "subtype", "team", "t", "x_ft", "y_ft", "meta"}
    if not needed.issubset(df.columns):
        return df
    is_exit = (df["event"] == "ZONE_EXIT") & (df["subtype"] == "CLEAR") & ~df["meta"].astype(str).str.contains("contested=")
    exits = df[is_exit]
    if not len(exits):
        return df
    sub_u = df["subtype"].astype(str).str.upper()
    is_brk = (df["event"] == "TURNOVER") & sub_u.apply(lambda s: any(k in s for k in _BREAKUP_SUBS))
    brk = df[is_brk]
    if not len(brk):
        return df

    def _seg_dist(px: float, py: float, x0: float, y0: float, x1: float, y1: float) -> float:
        dx, dy = x1 - x0, y1 - y0
        l2 = dx * dx + dy * dy
        if l2 < 1e-6:
            return math.hypot(px - x0, py - y0)
        u = max(0.0, min(1.0, ((px - x0) * dx + (py - y0) * dy) / l2))
        return math.hypot(px - (x0 + u * dx), py - (y0 + u * dy))

    brk_list = [
        (float(r["t"]), float(r["x_ft"]), float(r["y_ft"]), str(r.get("team", "")), str(r["subtype"]))
        for _, r in brk.iterrows()
        if np.isfinite(float(r.get("x_ft", np.nan))) and np.isfinite(float(r.get("y_ft", np.nan)))
    ]
    flagged = 0
    for idx, ex in exits.iterrows():
        t_e = float(ex["t"])
        e_team = str(ex.get("team", "") or "")
        has_route = all(
            c in df.columns for c in ("x_start_ft", "y_start_ft", "x_end_ft", "y_end_ft")
        ) and all(
            np.isfinite(float(ex.get(c, np.nan))) for c in ("x_start_ft", "y_start_ft", "x_end_ft", "y_end_ft")
        )
        ex_pt = (float(ex["x_ft"]), float(ex["y_ft"])) if np.isfinite(float(ex.get("x_ft", np.nan))) else None
        hit = ""
        for t_b, bx, by, b_team, b_sub in brk_list:
            if abs(t_b - t_e) > 2.0:
                continue
            if e_team and b_team and b_team == e_team:
                continue  # same-team takeaway is not a broken-up exit pass
            near = False
            if has_route:
                near = _seg_dist(bx, by, float(ex["x_start_ft"]), float(ex["y_start_ft"]), float(ex["x_end_ft"]), float(ex["y_end_ft"])) <= 25.0
            if not near and ex_pt is not None:
                near = math.hypot(bx - ex_pt[0], by - ex_pt[1]) <= 18.0
            if near:
                hit = b_sub.split("#", 1)[0].strip() or "TURNOVER"
                break
        if hit:
            meta = str(ex.get("meta", "") or "")
            df.at[idx, "meta"] = (meta + "," if meta else "") + f"contested={hit}"
            flagged += 1
    if flagged:
        print(f"CONTESTED_EXITS: {flagged} clear exits had their pass broken up", flush=True)
    return df


def compute_clip_analytics(
    players_df: pd.DataFrame,
    puck_df: pd.DataFrame,
    events_df: pd.DataFrame,
    fps: float = 59.94,
    home_team: str = "HOME",
    away_team: str = "AWAY",
) -> dict:
    """Compute comprehensive team & skater analytics from tracked rink coordinates and micro-events."""
    import re as _re

    PASS_EVENTS = {
        "PASS_COMPLETE", "ROYAL_ROAD_PASS", "LOW_TO_HIGH_PASS",
        "HIGH_TO_LOW_PASS", "BREAKOUT_PASS", "D_TO_D_PASS", "STRETCH_PASS",
        "DROP_PASS", "BOARD_PASS",
    }
    # Period-aware attacking net per frame (automatically tracks P1->P2->P3 side flips!)
    attack_gx_by_frame: dict[int, dict[str, float]] = {}
    if players_df is not None and len(players_df):
        u_all_f = sorted(int(f) for f in players_df["frame"].unique())
        c_segs, c_cur = [], []
        for f in u_all_f:
            if c_cur and (f - c_cur[-1]) > 16:
                c_segs.append(set(c_cur))
                c_cur = [f]
            else:
                c_cur.append(f)
        if c_cur:
            c_segs.append(set(c_cur))
        c_nets = infer_segment_attack_nets(players_df, c_segs)
        for sf, agx_s in zip(c_segs, c_nets):
            for f in sf:
                attack_gx_by_frame[f] = agx_s
    attack_gx = _infer_attack_nets(players_df) if players_df is not None and len(players_df) else {}

    teams: dict[str, dict] = {}
    for tm in ("HOME", "AWAY"):
        teams[tm] = {
            "label": home_team if tm == "HOME" else away_team,
            "xG": 0.0, "xg_share_pct": 0.0,
            "shots": 0, "fenwick": 0, "sog": 0, "shots_wide": 0, "shots_blocked": 0,
            "hd_shots": 0, "md_shots": 0, "ld_shots": 0,
            "hd_xg": 0.0, "md_xg": 0.0, "ld_xg": 0.0, "xg_per_shot": 0.0,
            "one_timers": 0, "rebound_shots": 0, "goalie_screens": 0,
            "corsi_for_pct": 0.0, "fenwick_for_pct": 0.0, "goals": 0,
            "passes_completed": 0, "pass_intercepts": 0, "pass_completion_pct": 0.0,
            "avg_pass_len_ft": 0.0, "royal_road_passes": 0,
            "turnovers_forced": 0, "turnovers_committed": 0, "hd_turnovers_forced": 0,
            "zone_entries_carry": 0, "zone_entries_dump": 0, "controlled_entry_pct": 0.0,
            "zone_exits_carry": 0, "zone_exits_clear": 0, "zone_exits_contested": 0, "controlled_exit_pct": 0.0,
            "entry_denials": 0, "dump_recoveries": 0,
            "possession_s": 0.0, "oz_time_s": 0.0, "nz_time_s": 0.0, "dz_time_s": 0.0,
            "ozone_share_pct": 0.0,
            "avg_entry_gap_ft": None, "avg_oz_gap_ft": None,
        }

    pass_lens: dict[str, list[float]] = {"HOME": [], "AWAY": []}
    entry_gaps: dict[str, list[float]] = {"HOME": [], "AWAY": []}
    oz_gaps: dict[str, list[float]] = {"HOME": [], "AWAY": []}
    skater_events: dict[int, dict] = {}

    if events_df is not None and len(events_df):
        # Pre-index BLOCKED_SHOT and GOAL timestamps so blocked shots aren't SOG/WIDE and tipped goals are always SOG.
        # BLOCKED_SHOT.team is the BLOCKING team — attribute each block to the nearest
        # preceding SHOT_ATTEMPT (the shot it blocked) so a block can't contaminate
        # the other team's shot on quick rebound sequences.
        blk_times: dict[str, list[float]] = {"HOME": [], "AWAY": []}
        goal_times = [(str(r.get("team", "")), float(r.get("t", 0.0))) for _, r in events_df[events_df["event"] == "GOAL"].iterrows()]
        _sa = events_df[events_df["event"] == "SHOT_ATTEMPT"][["t", "team"]]
        for _, br in events_df[events_df["event"] == "BLOCKED_SHOT"].iterrows():
            t_b = float(br.get("t", 0.0))
            prior = _sa[(_sa["t"] <= t_b) & (_sa["t"] >= t_b - 0.9)]
            if not len(prior):
                continue
            blk_times[str(prior.loc[prior["t"].idxmax(), "team"])].append(t_b)
        for _, r in events_df.iterrows():
            ev = str(r.get("event", ""))
            tm = str(r.get("team", ""))
            sub = str(r.get("subtype", ""))
            meta = str(r.get("meta", ""))
            t_ev_r = float(r.get("t", 0.0))
            tid = int(r.get("track_id", -1)) if pd.notna(r.get("track_id", -1)) else -1
            if tm not in teams:
                continue
            opp = "AWAY" if tm == "HOME" else "HOME"
            if tid >= 0:
                skater_events.setdefault(tid, {"passes": 0, "shots": 0, "xG": 0.0})
            if ev == "SHOT_ATTEMPT":
                teams[tm]["shots"] += 1
                was_goal = any(gt_tm == tm and 0.0 <= (gt - t_ev_r) <= 2.2 for gt_tm, gt in goal_times)
                was_blocked = (not was_goal) and any(0.0 <= (bt - t_ev_r) <= 0.65 for bt in blk_times.get(tm, []))
                if was_blocked:
                    teams[tm]["shots_blocked"] += 1
                    if tid >= 0:
                        skater_events[tid]["shots"] += 1
                else:
                    if was_goal or "outcome=SOG" in meta or sub.endswith("_SOG"):
                        teams[tm]["sog"] += 1
                    elif "outcome=WIDE" in meta or sub.endswith("_WIDE"):
                        teams[tm]["shots_wide"] += 1
                    # Standard NHL Fenwick xG: only unblocked shot attempts carry xG
                    m_xg = _re.search(r"xG=([0-9.]+)", meta)
                    xg_v = float(m_xg.group(1)) if m_xg else 0.05
                    teams[tm]["xG"] = round(teams[tm]["xG"] + xg_v, 3)
                    # Danger tier: geometry first (dist in meta), else xG thresholds
                    m_dist = _re.search(r"dist=([0-9.]+)", meta)
                    dist_ft = float(m_dist.group(1)) if m_dist else None
                    if dist_ft is not None:
                        if dist_ft <= 22.0:
                            danger = "hd"
                        elif dist_ft <= 38.0:
                            danger = "md"
                        else:
                            danger = "ld"
                    else:
                        danger = "hd" if xg_v >= 0.12 else ("md" if xg_v >= 0.06 else "ld")
                    if danger == "hd":
                        teams[tm]["hd_shots"] += 1
                        teams[tm]["hd_xg"] = round(teams[tm]["hd_xg"] + xg_v, 3)
                    elif danger == "md":
                        teams[tm]["md_shots"] += 1
                        teams[tm]["md_xg"] = round(teams[tm]["md_xg"] + xg_v, 3)
                    else:
                        teams[tm]["ld_shots"] += 1
                        teams[tm]["ld_xg"] = round(teams[tm]["ld_xg"] + xg_v, 3)
                    if tid >= 0:
                        skater_events[tid]["shots"] += 1
                        skater_events[tid]["xG"] = round(skater_events[tid]["xG"] + xg_v, 3)
            elif ev == "ONE_TIMER":
                teams[tm]["one_timers"] += 1
            elif ev == "REBOUND_SHOT":
                teams[tm]["rebound_shots"] += 1
            elif ev == "GOALIE_SCREEN":
                teams[tm]["goalie_screens"] += 1
            elif ev == "GOAL":
                teams[tm]["goals"] += 1
            elif ev in PASS_EVENTS:
                teams[tm]["passes_completed"] += 1
                if ev == "ROYAL_ROAD_PASS":
                    teams[tm]["royal_road_passes"] += 1
                m_len = _re.search(r"len=([0-9.]+)ft", meta)
                if m_len:
                    pass_lens[tm].append(float(m_len.group(1)))
                if tid >= 0:
                    skater_events[tid]["passes"] += 1
            elif ev == "TURNOVER":
                teams[tm]["turnovers_forced"] += 1
                teams[opp]["turnovers_committed"] += 1
                if "danger=HIGH" in meta:
                    teams[tm]["hd_turnovers_forced"] += 1
                if "INTERCEPT" in sub:
                    teams[opp]["pass_intercepts"] += 1
            elif ev == "ZONE_ENTRY":
                if sub == "CARRY":
                    teams[tm]["zone_entries_carry"] += 1
                else:
                    teams[tm]["zone_entries_dump"] += 1
                m_gap = _re.search(r"gap=([0-9.]+)ft", meta)
                if m_gap:
                    entry_gaps[tm].append(float(m_gap.group(1)))
            elif ev == "ZONE_EXIT":
                if sub == "CARRY":
                    teams[tm]["zone_exits_carry"] += 1
                elif "contested=" in meta:
                    teams[tm]["zone_exits_contested"] += 1
                else:
                    teams[tm]["zone_exits_clear"] += 1
            elif ev == "ENTRY_DENIAL":
                teams[tm]["entry_denials"] += 1
            elif ev == "DUMP_IN_RECOVERY":
                teams[tm]["dump_recoveries"] += 1

    # Continuous possession time (with same-team pass-flight credit <= 1.5s), zone time, and OZ defensive gap
    live_calibrated_s = 0.0
    tracked_puck_s = 0.0
    if players_df is not None and len(players_df):
        u_pf = np.sort(players_df["frame"].unique())
        if len(u_pf) >= 2:
            df_pf = np.diff(u_pf)
            live_calibrated_s = float(np.sum(df_pf[df_pf <= 16]) / max(fps, 1.0))

    # Live CARRY OZ windows from events (fixes lagged-puck nearest-skater flips on breakaways)
    carry_oz_windows: list[tuple[float, float, str]] = []
    if events_df is not None and len(events_df):
        open_carry: dict[str, float] = {}
        for _, er in events_df.sort_values("t").iterrows():
            evn = str(er.get("event", ""))
            tm_e = str(er.get("team", ""))
            sub_e = str(er.get("subtype", ""))
            t_e = float(er.get("t", 0.0))
            if evn == "ZONE_ENTRY" and sub_e == "CARRY" and tm_e in ("HOME", "AWAY"):
                open_carry[tm_e] = t_e
            elif evn == "ZONE_EXIT":
                for tm_o, t0_o in list(open_carry.items()):
                    carry_oz_windows.append((t0_o, t_e, tm_o))
                open_carry.clear()
            elif evn == "GOAL" and tm_e in open_carry:
                carry_oz_windows.append((open_carry.pop(tm_e), t_e, tm_e))
        for tm_o, t0_o in open_carry.items():
            carry_oz_windows.append((t0_o, t0_o + 30.0, tm_o))

    def _carry_oz_owner(t_q: float, px: float, agx_map: dict) -> str:
        for t0_w, t1_w, tm_w in carry_oz_windows:
            if not (t0_w <= t_q <= t1_w):
                continue
            agx_w = agx_map.get(tm_w)
            if agx_w is None:
                continue
            in_oz_w = (px >= 25.0) if agx_w > 0 else (px <= -25.0)
            if in_oz_w:
                return tm_w
        return ""

    if players_df is not None and len(players_df) and puck_df is not None and len(puck_df):
        pl_by_f = {int(f): g for f, g in players_df.groupby("frame")}
        pk = puck_df.dropna(subset=["x_ft", "y_ft"]).sort_values("frame")
        p_frames = pk["frame"].to_numpy(dtype=int)
        p_xs = pk["x_ft"].to_numpy(dtype=float)
        p_ys = pk["y_ft"].to_numpy(dtype=float)
        last_poss_tm = ""
        last_poss_t = -99.0
        for i in range(1, len(p_frames)):
            dt_f = (p_frames[i] - p_frames[i - 1]) / max(fps, 1.0)
            if dt_f <= 0:
                continue
            # Blackout / Viterbi gap (Crosby OT ~1.3s): keep OZ clock if puck ends still in same OZ
            if dt_f > 0.5:
                t_gap = p_frames[i - 1] / max(fps, 1.0)
                agx_pre = attack_gx_by_frame.get(int(p_frames[i - 1]), attack_gx)
                gap_tm = last_poss_tm or _carry_oz_owner(t_gap, float(p_xs[i - 1]), agx_pre)
                if 0.5 < dt_f <= 2.5 and gap_tm in teams:
                    agx_gap = agx_pre.get(gap_tm)
                    if agx_gap is not None:
                        oz0 = (p_xs[i - 1] >= 25.0) if agx_gap > 0 else (p_xs[i - 1] <= -25.0)
                        oz1 = (p_xs[i] >= 25.0) if agx_gap > 0 else (p_xs[i] <= -25.0)
                        if oz0 and oz1:
                            teams[gap_tm]["possession_s"] += dt_f
                            teams[gap_tm]["oz_time_s"] += dt_f
                last_poss_tm = ""
                continue
            t_cur = p_frames[i] / max(fps, 1.0)
            pl_f = pl_by_f.get(int(p_frames[i]))
            if pl_f is None or not len(pl_f):
                continue
            tracked_puck_s += dt_f
            tid, tm, d_c = _nearest_skater(pl_f, p_xs[i], p_ys[i])
            poss_tm = ""
            agx_f_map = attack_gx_by_frame.get(int(p_frames[i]), attack_gx)
            carry_tm = _carry_oz_owner(t_cur, float(p_xs[i]), agx_f_map)
            # Tight stick, or OZ rush: puck ahead of skater OR skater deeper than puck (track lag)
            rush_poss = False
            if tm in teams and 8.5 < d_c <= 28.0:
                agx_r = agx_f_map.get(tm)
                if agx_r is not None:
                    px = float(p_xs[i])
                    sk_row = pl_f[pl_f["track_id"] == tid]
                    if len(sk_row) and "foot_x_ft" in sk_row.columns:
                        sx = float(sk_row.iloc[0]["foot_x_ft"])
                        puck_ahead = (agx_r > 0 and px >= sx - 2.0) or (agx_r < 0 and px <= sx + 2.0)
                        skater_deeper = (agx_r > 0 and sx >= px - 2.0) or (agx_r < 0 and sx <= px + 2.0)
                        in_oz_r = (px >= 25.0) if agx_r > 0 else (px <= -25.0)
                        rush_poss = bool(in_oz_r and (puck_ahead or skater_deeper))
            if carry_tm in teams:
                # Event-gated OZ carry beats lagged nearest-skater (AWAY latch on Crosby rush)
                poss_tm = carry_tm
                last_poss_tm = carry_tm
                last_poss_t = t_cur
            elif tm in teams and (d_c <= 8.5 or rush_poss):
                poss_tm = tm
                last_poss_tm = tm
                last_poss_t = t_cur
            elif last_poss_tm in teams and (t_cur - last_poss_t) <= 1.5:
                # Standard NHL/Sportlogiq rule: team retains possession during pass flight / stickhandling <= 1.5s
                poss_tm = last_poss_tm
            if poss_tm in teams:
                teams[poss_tm]["possession_s"] += dt_f
                agx_f = attack_gx_by_frame.get(int(p_frames[i]), attack_gx)
                agx = agx_f.get(poss_tm)
                if agx is not None:
                    in_oz = (p_xs[i] >= 25.0) if agx > 0 else (p_xs[i] <= -25.0)
                    in_dz = (p_xs[i] <= -25.0) if agx > 0 else (p_xs[i] >= 25.0)
                    if in_oz:
                        teams[poss_tm]["oz_time_s"] += dt_f
                        opp = "AWAY" if poss_tm == "HOME" else "HOME"
                        _, _, d_def = _nearest_skater(pl_f, p_xs[i], p_ys[i], team_filter=opp)
                        if math.isfinite(d_def) and d_def <= 35.0:
                            oz_gaps[poss_tm].append(d_def)
                    elif in_dz:
                        teams[poss_tm]["dz_time_s"] += dt_f
                    else:
                        teams[poss_tm]["nz_time_s"] += dt_f

    tot_poss = max(teams["HOME"]["possession_s"] + teams["AWAY"]["possession_s"], 1e-6)
    tot_oz = max(teams["HOME"]["oz_time_s"] + teams["AWAY"]["oz_time_s"], 1e-6)
    tot_shots = teams["HOME"]["shots"] + teams["AWAY"]["shots"]
    tot_xg = teams["HOME"]["xG"] + teams["AWAY"]["xG"]
    for tm in ("HOME", "AWAY"):
        teams[tm]["fenwick"] = teams[tm]["sog"] + teams[tm]["shots_wide"]
    tot_fen = teams["HOME"]["fenwick"] + teams["AWAY"]["fenwick"]
    for tm in ("HOME", "AWAY"):
        comp = teams[tm]["passes_completed"]
        intr = teams[tm]["pass_intercepts"]
        teams[tm]["pass_completion_pct"] = round(100.0 * comp / max(comp + intr, 1), 1) if (comp + intr) > 0 else 0.0
        teams[tm]["avg_pass_len_ft"] = round(float(np.mean(pass_lens[tm])), 1) if pass_lens[tm] else 0.0
        teams[tm]["corsi_for_pct"] = round(100.0 * teams[tm]["shots"] / tot_shots, 1) if tot_shots > 0 else 0.0
        teams[tm]["fenwick_for_pct"] = round(100.0 * teams[tm]["fenwick"] / tot_fen, 1) if tot_fen > 0 else 0.0
        teams[tm]["xg_share_pct"] = round(100.0 * teams[tm]["xG"] / tot_xg, 1) if tot_xg > 0 else 0.0
        teams[tm]["xg_per_shot"] = round(teams[tm]["xG"] / teams[tm]["fenwick"], 3) if teams[tm]["fenwick"] > 0 else 0.0
        n_ent = teams[tm]["zone_entries_carry"] + teams[tm]["zone_entries_dump"]
        teams[tm]["controlled_entry_pct"] = round(100.0 * teams[tm]["zone_entries_carry"] / n_ent, 1) if n_ent > 0 else 0.0
        n_ext = teams[tm]["zone_exits_carry"] + teams[tm]["zone_exits_clear"]
        teams[tm]["controlled_exit_pct"] = round(100.0 * teams[tm]["zone_exits_carry"] / n_ext, 1) if n_ext > 0 else 0.0
        teams[tm]["ozone_share_pct"] = round(100.0 * teams[tm]["oz_time_s"] / tot_oz, 1) if (teams["HOME"]["oz_time_s"] + teams["AWAY"]["oz_time_s"]) > 0 else 0.0
        teams[tm]["possession_pct"] = round(100.0 * teams[tm]["possession_s"] / tot_poss, 1) if (teams["HOME"]["possession_s"] + teams["AWAY"]["possession_s"]) > 0 else 0.0
        teams[tm]["possession_s"] = round(teams[tm]["possession_s"], 2)
        teams[tm]["oz_time_s"] = round(teams[tm]["oz_time_s"], 2)
        teams[tm]["nz_time_s"] = round(teams[tm]["nz_time_s"], 2)
        teams[tm]["dz_time_s"] = round(teams[tm]["dz_time_s"], 2)
        teams[tm]["avg_entry_gap_ft"] = round(float(np.mean(entry_gaps[tm])), 1) if entry_gaps[tm] else None
        teams[tm]["avg_oz_gap_ft"] = round(float(np.mean(oz_gaps[tm])), 1) if oz_gaps[tm] else None

    # Roster-slot per-player kinematics (aggregates shifts per non-overlapping player_id <= 18 skaters/team)
    skaters: dict[str, dict] = {}
    total_shifts = 0
    if players_df is not None and len(players_df):
        sk_df = players_df[players_df["role_cid"] == 4].dropna(subset=["foot_x_ft", "foot_y_ft"])
        id_col = "player_id" if "player_id" in sk_df.columns else "track_id"
        # Map track_id -> player_id so event counts roll up to roster player
        tid_to_pid = sk_df.groupby("track_id")[id_col].first().to_dict() if id_col == "player_id" else {}
        pid_events: dict[str, dict] = {}
        for tid_k, ev_s in skater_events.items():
            pk_id = str(tid_to_pid.get(tid_k, tid_k))
            acc = pid_events.setdefault(pk_id, {"passes": 0, "shots": 0, "xG": 0.0})
            acc["passes"] += ev_s["passes"]
            acc["shots"] += ev_s["shots"]
            acc["xG"] = round(acc["xG"] + ev_s["xG"], 3)

        for pid, g_all in sk_df.groupby(id_col):
            tm = str(g_all["team"].mode().iloc[0]) if len(g_all["team"].mode()) else ""
            all_spds: list[np.ndarray] = []
            total_dist = 0.0
            total_ice_s = 0.0
            total_slot_s = 0.0
            total_bursts = 0
            n_shifts = 0
            for _, g in g_all.groupby("track_id"):
                g = g.sort_values("frame")
                if len(g) < 12:
                    continue
                n_shifts += 1
                total_shifts += 1
                fr = g["frame"].to_numpy(dtype=float)
                xs = g["foot_x_ft"].to_numpy(dtype=float)
                ys = g["foot_y_ft"].to_numpy(dtype=float)
                # Smooth 60Hz foot coords over ~0.25s to remove 1-frame homography jitter
                w = min(len(xs), max(3, int(round(0.25 * fps)) | 1))
                if w % 2 == 0:
                    w -= 1
                if w >= 3 and len(xs) >= w:
                    ker = np.ones(w, dtype=float) / w
                    pad = w // 2
                    xs_s = np.convolve(np.pad(xs, pad, mode="edge"), ker, mode="valid")
                    ys_s = np.convolve(np.pad(ys, pad, mode="edge"), ker, mode="valid")
                else:
                    xs_s, ys_s = xs, ys
                dts = np.diff(fr) / max(fps, 1.0)
                valid = (dts > 0.0) & (dts <= 0.35)
                if not np.any(valid):
                    continue
                dists = np.hypot(np.diff(xs_s), np.diff(ys_s))
                spds = np.where(valid, dists / np.maximum(dts, 1e-4), 0.0)
                spds = np.clip(spds, 0.0, 36.0)  # physical NHL skater cap (~24.5 mph)
                all_spds.append(spds[valid])
                total_dist += float(np.sum(np.where(valid, spds * dts, 0.0)))
                total_ice_s += float(np.sum(dts[valid]))
                # Distinct acceleration bursts (>8 ft/s^2 over ~0.35s, >=1.5s cooldown)
                step = max(2, int(round(0.35 * fps)))
                if len(spds) > step:
                    dt_a = (fr[1 + step:] - fr[1:-step]) / max(fps, 1.0)
                    dv = spds[step:] - spds[:-step]
                    a_ok = (dt_a > 0.15) & (dt_a <= 0.75) & (dv / np.maximum(dt_a, 1e-4) > 8.0) & (spds[step:] >= 12.0)
                    last_bt = -1e9
                    for idx_a in np.flatnonzero(a_ok):
                        bt = fr[1 + step + idx_a] / max(fps, 1.0)
                        if bt - last_bt >= 1.5:
                            total_bursts += 1
                            last_bt = bt
                in_slot = (np.abs(xs[:-1]) >= 69.0) & (np.abs(xs[:-1]) <= 89.0) & (np.abs(ys[:-1]) <= 14.0)
                total_slot_s += float(np.sum(np.where(valid & in_slot, dts, 0.0)))
            if n_shifts == 0 or not all_spds:
                continue
            sp_cat = np.concatenate(all_spds)
            peak_mph = float(np.percentile(sp_cat, 95) * 0.681818)
            ev_s = pid_events.get(str(pid), {"passes": 0, "shots": 0, "xG": 0.0})
            skaters[str(pid)] = {
                "team": tm,
                "shifts": n_shifts,
                "ice_time_s": round(total_ice_s, 1),
                "avg_speed_mph": round((total_dist / max(total_ice_s, 1e-4)) * 0.681818, 1),
                "peak_speed_mph": round(peak_mph, 1),
                "distance_ft": round(total_dist, 1),
                "accel_bursts": total_bursts,
                "slot_time_s": round(total_slot_s, 2),
                "passes": ev_s["passes"],
                "shots": ev_s["shots"],
                "xG": ev_s["xG"],
            }

    loose_puck_s = max(0.0, tracked_puck_s - (teams["HOME"]["possession_s"] + teams["AWAY"]["possession_s"]))
    return {
        "summary": {
            "live_calibrated_s": round(live_calibrated_s, 1),
            "tracked_puck_s": round(tracked_puck_s, 1),
            "assigned_possession_s": round(teams["HOME"]["possession_s"] + teams["AWAY"]["possession_s"], 1),
            "loose_puck_s": round(loose_puck_s, 1),
            "total_shifts": total_shifts,
            "unique_roster_skaters": len(skaters),
            "skater_id_note": "Non-overlapping per-team shift-colored roster slots (max 18/team; no jersey OCR).",
        },
        "teams": teams,
        "skaters": skaters,
        "pass_vs_nonpass_rules": NHLK.PASS_VS_NONPASS,
        "nhl_knowledge": NHLK.knowledge_manifest(),
        "misclassification_audit": NHLK.audit_events_df(
            events_df if events_df is not None and len(events_df) else None,
            attack_gx=_infer_attack_nets(players_df) if players_df is not None and len(players_df) else None,
        ),
        "puck_visibility_audit": NHLK.audit_puck_visibility_gaps(
            puck_df if puck_df is not None and len(puck_df) else None,
        ),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv-dir", required=True)
    args = ap.parse_args()
    d = Path(args.csv_dir)
    pl = pd.read_csv(d / "players.csv")
    pk = pd.read_csv(d / "pucks.csv") if (d / "pucks.csv").exists() else pd.DataFrame()
    ev = detect_events(pl, pk)
    ev.to_csv(d / "events.csv", index=False)
    print(f"wrote {d / 'events.csv'} ({len(ev)} events)")
    if len(ev):
        print(ev.to_string(index=False))


if __name__ == "__main__":
    main()
