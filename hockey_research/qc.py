"""Per-clip QC: flags outliers that indicate a pipeline stage needs refining.

severity:
  refine - likely detection/tracking/homography error; fix the named stage
  review - suspicious but may be valid; check sample manually
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import events as EV

# Thresholds (NHL rink ft / mph)
PUCK_COVERAGE_MIN = 0.25      # puck found in <25% of player-frames
DROP_RATIO_MAX = 0.50         # sanitizer removed >50% of raw puck rows
STATIC_FRAC_MAX = 0.30        # >30% of clean puck steps are <0.5 ft (stuck lock)
PUCK_P95_MPH_MAX = 110.0      # 95th pct clean puck speed
PASS_LEN_MAX_FT = 120.0
FOOT_NAN_MAX = 0.50           # player foot-point homography NaN ratio
PLAYERS_PER_FRAME_MIN = 8     # median on-ice count (6 skaters x2 + goalies)
PLAYERS_PER_FRAME_MAX = 14   # median upper bound
CROWD_MAX = 16                # any-frame max on-ice count


def _flag(out, cid, gid, check, value, thr, sev, note=""):
    out.append({
        "game_id": gid, "clip_id": cid, "check": check,
        "value": None if value is None else round(float(value), 3),
        "threshold": thr, "severity": sev, "note": note,
    })


def qc_clip(
    pl: pd.DataFrame,
    pk_raw: pd.DataFrame,
    pk: pd.DataFrame,
    ev: pd.DataFrame,
    game_id: int | None = None,
    clip_id: int | None = None,
) -> list[dict]:
    flags: list[dict] = []
    n_frames = int(pl["frame"].nunique()) if len(pl) and "frame" in pl.columns else 0

    # Player stage
    if n_frames:
        per_frame = pl.groupby("frame").size()
        med = float(per_frame.median())
        mx = float(per_frame.max())
        if med < PLAYERS_PER_FRAME_MIN or med > PLAYERS_PER_FRAME_MAX:
            _flag(flags, clip_id, game_id, "players_per_frame_median", med,
                  f"[{PLAYERS_PER_FRAME_MIN},{PLAYERS_PER_FRAME_MAX}]", "refine",
                  "detector/tracker count off; check role filter or ice mask")
        if mx > CROWD_MAX:
            _flag(flags, clip_id, game_id, "players_per_frame_max", mx, CROWD_MAX, "review",
                  "crowd/bench false positives")
        if "foot_x_ft" in pl.columns:
            nan_r = float(pl["foot_x_ft"].isna().mean())
            if nan_r > FOOT_NAN_MAX:
                _flag(flags, clip_id, game_id, "foot_nan_ratio", nan_r, FOOT_NAN_MAX, "refine",
                      "homography missing for many players (H not calibrated)")

    # Puck stage
    n_raw = int(len(pk_raw))
    n_clean = int(len(pk))
    if n_frames:
        cov = n_clean / max(1, n_frames)
        if cov < PUCK_COVERAGE_MIN:
            _flag(flags, clip_id, game_id, "puck_coverage", cov, PUCK_COVERAGE_MIN, "refine",
                  "puck rarely found; improve candidate detector or lower conf")
    if n_raw:
        drop = (n_raw - n_clean) / n_raw
        if drop > DROP_RATIO_MAX:
            _flag(flags, clip_id, game_id, "puck_drop_ratio", drop, DROP_RATIO_MAX, "refine",
                  "sanitizer removing most candidates; detector is noisy")
    if n_clean >= 3 and "t" in pk.columns:
        ps = pk.sort_values("t")
        dt = ps["t"].diff().to_numpy()
        step = np.hypot(ps["x_ft"].diff().to_numpy(), ps["y_ft"].diff().to_numpy())
        ok = (dt > 0) & (dt < 0.5)
        if ok.any():
            spd = step[ok] / dt[ok] * 0.681818
            p95 = float(np.percentile(spd, 95))
            if p95 > PUCK_P95_MPH_MAX:
                _flag(flags, clip_id, game_id, "puck_speed_p95_mph", p95, PUCK_P95_MPH_MAX, "refine",
                      "residual jumps after sanitize; tighten kinematic gate")
            static = float(((step[ok] / dt[ok]) < 1.5).mean())  # <1.5 ft/s (~1 mph), frame-rate invariant
            if static > STATIC_FRAC_MAX:
                _flag(flags, clip_id, game_id, "puck_static_frac", static, STATIC_FRAC_MAX, "refine",
                      "puck lock stuck on static object (<1 mph); tighten static suppression")

    # Event stage
    if not len(ev):
        _flag(flags, clip_id, game_id, "events_zero", 0, ">0", "review", "no events emitted")
        return flags

    passes = ev[ev["event"].astype(str).str.contains("PASS")]
    if len(passes):
        plen = np.hypot(passes["x_end_ft"] - passes["x_start_ft"], passes["y_end_ft"] - passes["y_start_ft"])
        bad = int((plen > PASS_LEN_MAX_FT).sum())
        if bad:
            _flag(flags, clip_id, game_id, "pass_len_gt_120ft", bad, 0, "refine",
                  "receiver/passer link wrong or puck jump")
        zero = int((plen < 0.5).sum())
        if zero:
            _flag(flags, clip_id, game_id, "pass_zero_len", zero, 0, "review",
                  "passer==receiver location; check attribution")

    shots = ev[ev["event"].isin(["SHOT_ATTEMPT", "ONE_TIMER", "REBOUND_SHOT", "RUSH_SHOT"])]
    if len(shots):
        # Synthesized image-space shots carry NaN endpoints (no homography) — nothing to project.
        shots_proj = shots[pd.to_numeric(shots["x_end_ft"], errors="coerce").notna()]
        off = int((shots_proj["x_end_ft"].abs().round(1) != 89.0).sum()) if len(shots_proj) else 0
        if off:
            _flag(flags, clip_id, game_id, "shot_end_off_goal_line", off, 0, "refine",
                  "projection to goal line failed")

    ze = ev[ev["event"].isin(["ZONE_ENTRY", "ZONE_EXIT"])]
    if len(ze):
        off = int((ze["x_ft"].abs().round(1) != 25.0).sum())
        if off:
            _flag(flags, clip_id, game_id, "zone_x_not_blueline", off, 0, "refine",
                  "blue-line interpolation failed")
        # Skater-carry false entry: both endpoints already deep OZ / behind net (never crossed blue)
        if {"x_start_ft", "x_end_ft"}.issubset(ze.columns):
            behind = ze[
                (ze["event"] == "ZONE_ENTRY")
                & (ze["x_start_ft"].abs() >= 86.0)
                & (ze["x_end_ft"].abs() >= 86.0)
            ]
            if len(behind):
                _flag(flags, clip_id, game_id, "zone_entry_behind_net", len(behind), 0, "hard",
                      "ZONE_ENTRY while skater stayed |x|>=86 (not a blue-line carry)")

    oob = ev[(ev[["x_start_ft", "x_end_ft"]].abs() > 100).any(axis=1)
             | (ev[["y_start_ft", "y_end_ft"]].abs() > 42.5).any(axis=1)]
    if len(oob):
        _flag(flags, clip_id, game_id, "event_out_of_rink", len(oob), 0, "refine",
              "event coords outside rink; homography drift")

    # --- Metric hard/soft fails (10k refine queue) ---
    import re as _re

    ents = ev[ev["event"] == "ZONE_ENTRY"].sort_values("t")
    if len(ents):
        y_bad = int((ents["y_ft"].abs() > 38.0).sum())
        if y_bad:
            _flag(flags, clip_id, game_id, "zone_entry_y_oob", y_bad, 0, "refine",
                  "blue-line entry |y|>38 (glass/off-ice hop)")
        spam = 0
        for i in range(1, len(ents)):
            a, b = ents.iloc[i - 1], ents.iloc[i]
            if a["team"] == b["team"] and str(a["subtype"]) == "CARRY" and str(b["subtype"]) == "CARRY":
                if 0.0 < float(b["t"]) - float(a["t"]) < 1.5:
                    spam += 1
        if spam:
            _flag(flags, clip_id, game_id, "zone_entry_spam", spam, 0, "refine",
                  "duplicate CARRY entries same team <1.5s")

    fos = ev[ev["event"] == "FACEOFF"]
    if len(fos) >= 2:
        _flag(flags, clip_id, game_id, "faceoff_multi", len(fos), 1, "review",
              "multiple faceoffs in short clip; check board-lock false FOs")

    shots = ev[ev["event"] == "SHOT_ATTEMPT"]
    goals = ev[ev["event"] == "GOAL"]
    goal_times = [(str(g["team"]), float(g["t"])) for _, g in goals.iterrows()]
    for _, r in shots.iterrows():
        meta = str(r.get("meta", ""))
        y0 = float(r.get("y_ft", 0.0))
        t_s = float(r.get("t", 0.0))
        tm_s = str(r.get("team", ""))
        scored = any(tm_s == gt and 0.0 <= (gtt - t_s) <= 2.5 for gt, gtt in goal_times)
        m_v = _re.search(r"v=([0-9.]+)mph", meta)
        mph = float(m_v.group(1)) if m_v else None
        # Wide-angle snap goals (SJS@VGK y≈-19) are valid; only flag board SOG with no GOAL
        if "outcome=SOG" in meta and abs(y0) >= 18.0 and not scored:
            _flag(flags, clip_id, game_id, "sog_board_release", abs(y0), 18.0, "refine",
                  "board-release SOG with no following GOAL")
        if "outcome=SOG" in meta and mph is not None and mph < 18.0 and abs(float(r.get("x_ft", 0))) < 75.0 and not scored:
            _flag(flags, clip_id, game_id, "sog_too_slow", mph, 18.0, "review",
                  "SOG with v<18mph outside crease")
    for _, g in goals.iterrows():
        gt = float(g["t"])
        tm = str(g["team"])
        prior = shots[(shots["team"] == tm) & ((gt - shots["t"]).between(0.0, 2.5))]
        if not len(prior):
            _flag(flags, clip_id, game_id, "goal_without_shot", gt, ">0 prior SOG", "refine",
                  "GOAL with no SHOT_ATTEMPT in prior 2.5s")

    return flags


def summarize(flags: list[dict]) -> dict:
    refine = sum(1 for f in flags if f["severity"] == "refine")
    review = sum(1 for f in flags if f["severity"] == "review")
    return {"n_refine": refine, "n_review": review, "needs_refine": refine > 0}
