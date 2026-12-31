"""Borderline-event adjudication: LLM judgment on ambiguous detections.

First principles: geometry decides clean cases (goal-line crossings, blue-line
crossings, speed gates). What geometry *can't* decide cleanly is exactly the set
of events sitting near decision boundaries — contested puck battles, carry-vs-
dump margin calls, ambiguous turnovers, synthesized events from fallback paths.
Those get sent to an LLM with compact trajectory context (puck path + nearest
skaters per team) so it can rule on things like "did the attacker actually keep
the puck through the blue line" or "who won that 50/50".

Only high-confidence verdicts are applied; everything is logged to
adjudication_report.json so we can measure whether the AI layer helps or hurts
before trusting it.
"""
from __future__ import annotations

import json
import math
import os
import re
from pathlib import Path

import numpy as np
import pandas as pd

MAX_CANDIDATES = 12
BATCH_SIZE = 6
MIN_RECLASSIFY_CONF = 0.65
MIN_DROP_CONF = 0.75
MIN_ADD_CONF = 0.70
# Puck-speed ceiling for believable tracking; beyond this the "puck" is a
# detection glitch and any event anchored to it is suspect.
TELEPORT_MPH = 130.0
# A puck burst at shot speed toward a net with no shot event nearby = missed shot.
MISSED_SHOT_MPH = 55.0
MISSED_SHOT_MIN_S = 0.25
COVER_WINDOW_S = 1.2

# Priority: lower = adjudicated first when over the cap.
_PRIORITY = {
    "GOAL": 0,
    "PUCK_BATTLE": 1,
    "TURNOVER": 2,
    "ZONE_ENTRY": 3,
    "ZONE_EXIT": 3,
    "SHOT_ATTEMPT": 4,
    "ONE_TIMER": 4,
    "REBOUND_SHOT": 4,
    "RUSH_SHOT": 4,
    "BLOCKED_SHOT": 4,
    "PASS_COMPLETE": 5,
    "D_TO_D_PASS": 5,
    "STRETCH_PASS": 5,
    "BOARD_PASS": 5,
    "DROP_PASS": 5,
    "ROYAL_ROAD_PASS": 5,
    "LOW_TO_HIGH_PASS": 5,
    "HIGH_TO_LOW_PASS": 5,
    "BREAKOUT_PASS": 5,
    "GOALIE_SCREEN": 3,
    "ENTRY_DENIAL": 3,
    "DUMP_IN_RECOVERY": 3,
    "ICING": 4,
    "FACEOFF": 6,
    # synthetic additions proposed by the coverage audit
    "__missed_shot__": 2,
    "__missed_zone__": 4,
}

SYSTEM_PROMPT = """You are an expert NHL hockey analyst adjudicating borderline calls
from an automated computer-vision event detector. The detector labels on-ice
events from player/puck tracking in rink feet (goal lines at x=±89 with mouth
|y|<=4.3, blue lines at x=±25, faceoff dots at x=±69, boards at y=±42.5).

You receive ONE candidate event plus its trajectory context: the puck's
x/y positions over ~3s around the event, and the nearest skaters per team with
their distance to the puck. Judge whether the detector's call is right.

Respond ONLY with a JSON array, one object per numbered candidate, in order:
[{"i": <n>, "verdict": "keep|reclassify|drop",
  "event": "<type or same>", "subtype": "<subtype or same>", "team": "<HOME|AWAY|same>",
  "confidence": <0.0-1.0>, "note": "<short reason>"}]

Rules:
- Event vocabulary is fixed: GOAL, SHOT_ATTEMPT, ZONE_ENTRY, ZONE_EXIT,
  TURNOVER, PUCK_BATTLE, PASS_COMPLETE, D_TO_D_PASS, STRETCH_PASS,
  ROYAL_ROAD_PASS, LOW_TO_HIGH_PASS, HIGH_TO_LOW_PASS, BREAKOUT_PASS,
  DROP_PASS, BOARD_PASS, ONE_TIMER, REBOUND_SHOT, RUSH_SHOT, BLOCKED_SHOT,
  GOALIE_SCREEN, ENTRY_DENIAL, DUMP_IN_RECOVERY, FACEOFF, ICING.
- Subtypes: SHOT_ATTEMPT -> *_SOG/*_WIDE/*_BLOCKED (prefix = release location:
  CREASE_SHOT, SLOT_SHOT, CIRCLE_SHOT, POINT_SHOT); ZONE_ENTRY -> CARRY/DUMP_IN;
  ZONE_EXIT -> CARRY/CLEAR; TURNOVER -> TAKEAWAY #n / PASS_INTERCEPT #n /
  GIVEAWAY #n.
- "keep" when the call is plausible; lower confidence if unsure.
- "reclassify" ONLY with clear geometric evidence (e.g. ZONE_ENTRY CARRY where
  the puck was poked off 2ft past the line = ENTRY_DENIAL or DUMP_IN; a
  "turnover" where the same player regained the puck 0.3s later = no turnover;
  a shot where the puck never exceeded 40 ft/s toward net = not a shot).
- "drop" only for physically impossible or duplicate events.
- Puck-battle calls: the winner is the team that emerges with possession —
  look at who controls the puck 1-2s after the engagement, not who touched it
  first.
- Some candidates are NOT existing events: they are gaps the coverage audit
  found in the puck trajectory (e.g. a 70mph puck burst toward a net with no
  SHOT_ATTEMPT logged). For those, verdict "add" creates the missing event —
  fill event/subtype/team from the trajectory evidence — or "reject" if the
  burst was a pass, a clear, or a tracking glitch. Never "add" a GOAL unless
  the puck clearly crosses the goal line inside the mouth (|y|<=4.3).
- Be conservative: borderline geometry means you should usually keep with
  moderate confidence, not reclassify on a hunch.
- Synthesized events (meta contains synth=) came from fallback detectors on
  uncalibrated/replay footage — judge them on the trajectory evidence alone."""


# Fixed event vocabulary (must match SYSTEM_PROMPT and events.py).
VALID_EVENTS = frozenset(_PRIORITY.keys()) - {"__missed_shot__", "__missed_zone__"}


def _load_cve():
    try:
        from hockey_research import claude_verify_events as CVE
    except ImportError:
        import claude_verify_events as CVE
    return CVE


def _meta(ev_row: pd.Series) -> str:
    return str(ev_row.get("meta", "") or "")


def _is_synth(ev_row: pd.Series) -> bool:
    return "synth=" in _meta(ev_row)


def _v_mph(meta: str) -> float | None:
    m = re.search(r"v=([0-9.]+)mph", meta)
    return float(m.group(1)) if m else None


def _gap_ft(meta: str) -> float | None:
    m = re.search(r"gap=([0-9.]+)ft", meta)
    return float(m.group(1)) if m else None


def _borderline_reason(r: pd.Series) -> str | None:
    """Why this event is ambiguous enough to spend an LLM call on."""
    ev = str(r.get("event", ""))
    meta = _meta(r)
    # Scorebug-reconciled goals are authoritative truth, not detector calls.
    if "synth=scorebug" in meta:
        return None
    if ev == "GOAL":
        return "goal_call"
    if _is_synth(r):
        return "synthesized"
    if ev == "PUCK_BATTLE":
        return "puck_battle_winner"
    if ev == "TURNOVER":
        sub0 = str(r.get("subtype", "") or "")
        if "GIVEAWAY" in sub0:
            return "giveaway_call"
        if "TAKEAWAY" in sub0 or "PASS_INTERCEPT" in sub0:
            return "takeaway_call"
        return "contested_turnover"
    if ev in ("ZONE_ENTRY", "ZONE_EXIT"):
        v = _v_mph(meta)
        g = _gap_ft(meta)
        # Carry/dump boundary: ~32mph carry cap; defender gap decides contested entries
        if v is not None and 24.0 <= v <= 40.0:
            return "carry_speed_boundary"
        if g is not None and 5.0 <= g <= 14.0:
            return "contested_gap"
        if "v=skate" in meta:
            return "skater_carry_inferred"
    # Event-type-specific judgment calls take precedence over generic
    # shot-boundary heuristics — the subtype IS the ambiguity.
    if ev == "REBOUND_SHOT":
        return "rebound_timing"
    if ev == "ONE_TIMER":
        return "one_timer_call"
    if ev == "ENTRY_DENIAL":
        return "entry_denial_kind"
    if ev == "DUMP_IN_RECOVERY":
        return "dump_recovery"
    if ev == "ICING":
        return "icing_call"
    if ev == "GOALIE_SCREEN":
        return "goalie_screen_call"
    if ev == "FACEOFF":
        return "faceoff_boundary"
    if ev in ("SHOT_ATTEMPT", "ONE_TIMER", "REBOUND_SHOT", "RUSH_SHOT", "BLOCKED_SHOT"):
        v = _v_mph(meta)
        try:
            dist = float(re.search(r"dist=([0-9.]+)ft", meta).group(1)) if re.search(r"dist=([0-9.]+)ft", meta) else None
        except Exception:
            dist = None
        if v is not None and v < 55.0 and (dist is None or dist > 30.0):
            return "shot_speed_boundary"
        if "outcome=WIDE" in meta and v is not None and v >= 70.0:
            return "fast_wide_shot"
        # SOG/WIDE/BLOCKED outcome boundary: moderate speed or a "wide" call
        # that still carried high xG — the goal-line projection decided it.
        if ("outcome=WIDE" in meta or "outcome=BLOCKED" in meta) and v is not None and v < 75.0:
            return "outcome_boundary"
        # xG inconsistent with distance/angle → possible bad homography.
        mxg = re.search(r"xG=([0-9.]+)", meta)
        if mxg and dist is not None:
            xg = float(mxg.group(1))
            if (xg >= 0.25 and dist >= 55.0) or (xg <= 0.02 and dist <= 15.0):
                return "xg_outlier"
    return None


def _puck_burst_suspect(pk: pd.DataFrame, t0: float, win: float = 0.4) -> bool:
    """True if puck speed near t0 exceeds believable tracking (>130mph) —
    events anchored to a teleporting 'puck' are usually glitches."""
    if pk is None or not len(pk) or "t" not in pk.columns:
        return False
    p = pk.dropna(subset=["x_ft", "y_ft", "t"])
    p = p[(p["t"] >= t0 - win) & (p["t"] <= t0 + win)].sort_values("t")
    if len(p) < 2:
        return False
    x = p["x_ft"].astype(float).values
    y = p["y_ft"].astype(float).values
    tt = p["t"].astype(float).values
    for i in range(1, len(p)):
        dt = tt[i] - tt[i - 1]
        if dt <= 1e-3:
            continue
        mph = math.hypot(x[i] - x[i - 1], y[i] - y[i - 1]) / dt * 0.6818
        if mph > TELEPORT_MPH:
            return True
    return False


def find_missed_candidates(ev: pd.DataFrame, pk: pd.DataFrame, max_n: int = 4) -> list[dict]:
    """Coverage audit: puck-trajectory evidence of events the detector missed.

    Two gap classes:
      - missed_shot: puck burst >=55mph for >=0.25s with no SHOT_ATTEMPT/GOAL
        within COVER_WINDOW_S (passes and clears are slower or cross lines).
      - missed_zone: puck x crossing a blue line (|x|=25) with no ZONE_ENTRY/
        ZONE_EXIT within COVER_WINDOW_S.
    Only calibrated puck tracks (finite x_ft/y_ft) are usable.
    """
    if pk is None or not len(pk) or "t" not in pk.columns or not len(ev):
        return []
    p = pk.dropna(subset=["x_ft", "y_ft", "t"]).sort_values("t")
    if len(p) < 8:
        return []
    tt = p["t"].astype(float).values
    xx = p["x_ft"].astype(float).values
    yy = p["y_ft"].astype(float).values

    ev_t = ev["t"].astype(float).values if "t" in ev.columns else np.array([])
    shot_ev = ev[ev["event"].isin(["SHOT_ATTEMPT", "ONE_TIMER", "REBOUND_SHOT",
                                    "RUSH_SHOT", "BLOCKED_SHOT", "GOAL"])]
    shot_t = shot_ev["t"].astype(float).values if len(shot_ev) else np.array([])
    zone_ev = ev[ev["event"].isin(["ZONE_ENTRY", "ZONE_EXIT"])]
    zone_t = zone_ev["t"].astype(float).values if len(zone_ev) else np.array([])

    def _covered(times: np.ndarray, t: float) -> bool:
        return bool(len(times) and np.min(np.abs(times - t)) <= COVER_WINDOW_S)

    missed = []
    # --- missed shots: sustained high-speed puck runs ---
    n = len(p)
    i = 0
    while i < n - 1:
        dt = tt[i + 1] - tt[i]
        if dt <= 1e-3:
            i += 1
            continue
        mph = math.hypot(xx[i + 1] - xx[i], yy[i + 1] - yy[i]) / dt * 0.6818
        if mph >= MISSED_SHOT_MPH:
            j = i
            while j + 1 < n:
                dtt = tt[j + 1] - tt[j]
                if dtt <= 1e-3:
                    break
                m2 = math.hypot(xx[j + 1] - xx[j], yy[j + 1] - yy[j]) / dtt * 0.6818
                if m2 < MISSED_SHOT_MPH * 0.7:
                    break
                j += 1
            dur = tt[j] - tt[i]
            # A "burst" containing teleport-step speeds is a tracking glitch,
            # not a missed shot — real pucks don't sustain >130mph.
            peak = 0.0
            for q in range(i, j):
                dtt = tt[q + 1] - tt[q]
                if dtt <= 1e-3:
                    continue
                peak = max(peak, math.hypot(xx[q + 1] - xx[q], yy[q + 1] - yy[q]) / dtt * 0.6818)
            if dur >= MISSED_SHOT_MIN_S and peak < TELEPORT_MPH:
                tm = 0.5 * (tt[i] + tt[j])
                # midpoint position of the burst
                k = int(np.argmin(np.abs(tt - tm)))
                if not _covered(shot_t, tm):
                    missed.append({
                        "idx": None, "kind": "__missed_shot__",
                        "reason": "missed_shot", "pri": _PRIORITY["__missed_shot__"],
                        "t": float(tm), "x": float(xx[k]), "y": float(yy[k]),
                        "mph": round(mph, 1), "dur": round(dur, 2),
                    })
            i = j + 1
        else:
            i += 1

    # --- missed zone events: blue-line crossings (x=±25) ---
    for i in range(1, n):
        x0, x1 = xx[i - 1], xx[i]
        dt_z = tt[i] - tt[i - 1]
        if dt_z <= 1e-3:
            continue
        if math.hypot(x1 - x0, yy[i] - yy[i - 1]) / dt_z * 0.6818 > TELEPORT_MPH:
            continue
        line_x = None
        if (x0 < 25.0 <= x1) or (x1 < 25.0 <= x0):
            line_x = 25.0
        elif (x0 < -25.0 <= x1) or (x1 < -25.0 <= x0):
            line_x = -25.0
        if line_x is not None:
            f = abs(line_x - x0) / max(abs(x1 - x0), 1e-6) if abs(x1 - x0) > 1e-6 else 0.5
            tc = tt[i - 1] + f * dt_z
            yc = yy[i - 1] + f * (yy[i] - yy[i - 1])
            xc = line_x
            # only count crossings within the rink width
            if abs(yc) > 45.0:
                continue
            if not _covered(zone_t, tc):
                missed.append({
                    "idx": None, "kind": "__missed_zone__",
                    "reason": "missed_zone_entry", "pri": _PRIORITY["__missed_zone__"],
                    "t": float(tc), "x": float(xc), "y": float(yc),
                })

    # de-dup zone crossings within 2s of each other
    missed.sort(key=lambda c: c["t"])
    out = []
    for c in missed:
        if c["kind"] == "__missed_zone__" and any(
            o["kind"] == "__missed_zone__" and abs(o["t"] - c["t"]) < 2.0 for o in out
        ):
            continue
        out.append(c)
        if len(out) >= max_n * 2:
            break
    return out


def select_borderline(ev: pd.DataFrame, pk: pd.DataFrame | None = None,
                      max_n: int = MAX_CANDIDATES,
                      missed: list[dict] | None = None) -> list[dict]:
    """Pick the events worth adjudicating, priority-ordered.

    `missed` carries coverage-audit candidates (idx=None, kind=__missed_*);
    they compete for the same budget so a clip full of borderline calls
    doesn't starve gap detection — and vice versa.
    """
    cands = list(missed or [])
    if len(ev):
        for i, r in ev.iterrows():
            reason = _borderline_reason(r)
            pri = _PRIORITY.get(str(r.get("event", "")), 9)
            if pk is not None and reason is not None and _puck_burst_suspect(
                pk, float(r.get("t", 0.0))
            ):
                reason = "teleport_suspect"
                pri = min(pri, 1)
            if reason is None:
                continue
            cands.append({"idx": int(i), "reason": reason, "pri": pri,
                          "t": float(r.get("t", 0.0))})
    cands.sort(key=lambda c: (c["pri"], c["t"]))
    return cands[:max_n]


def _puck_path(pk: pd.DataFrame, t0: float, window: float = 1.5, max_pts: int = 13) -> str:
    if pk is None or not len(pk) or "t" not in pk.columns:
        return "  puck: no track data"
    p = pk.dropna(subset=["x_ft", "y_ft", "t"])
    p = p[(p["t"] >= t0 - window) & (p["t"] <= t0 + window)].sort_values("t")
    if not len(p):
        return "  puck: no samples in window"
    if len(p) > max_pts:
        idx = np.linspace(0, len(p) - 1, max_pts).astype(int)
        p = p.iloc[sorted(set(idx))]
    lines = []
    prev = None
    for _, r in p.iterrows():
        t, x, y = float(r["t"]), float(r["x_ft"]), float(r["y_ft"])
        v = ""
        if prev is not None:
            dt = max(t - prev[0], 1e-3)
            spd = math.hypot(x - prev[1], y - prev[2]) / dt * 0.6818
            v = f" v={spd:.0f}mph"
        rel = t - t0
        mark = " <== EVENT" if abs(rel) < 0.05 else ""
        lines.append(f"  puck t{rel:+.2f}s x={x:.1f} y={y:.1f}{v}{mark}")
        prev = (t, x, y)
    return "\n".join(lines)


def _nearest_skaters(pl: pd.DataFrame, t0: float, x0: float, y0: float) -> str:
    if pl is None or not len(pl):
        return "  skaters: no track data"
    p = pl.dropna(subset=["foot_x_ft", "foot_y_ft", "t"])
    p = p[(p["t"] >= t0 - 0.25) & (p["t"] <= t0 + 0.25)]
    p = p[p["role_cid"] == 4] if "role_cid" in p.columns else p
    p = p[p["team"].isin(["HOME", "AWAY"])] if "team" in p.columns else p
    if not len(p):
        # widen window once
        p = pl.dropna(subset=["foot_x_ft", "foot_y_ft", "t"])
        p = p[(p["t"] >= t0 - 0.6) & (p["t"] <= t0 + 0.6)]
        p = p[p["role_cid"] == 4] if "role_cid" in p.columns else p
        if not len(p):
            return "  skaters: none near event"
    d = np.hypot(p["foot_x_ft"].astype(float) - x0, p["foot_y_ft"].astype(float) - y0)
    p = p.assign(_d=d).sort_values("_d")
    out = []
    for tm in ("HOME", "AWAY"):
        sub = p[p["team"] == tm].head(2)
        for _, r in sub.iterrows():
            tid = r.get("track_id", "?")
            out.append(
                f"  {tm} #{tid} d={float(r['_d']):.1f}ft xy=({float(r['foot_x_ft']):.1f},{float(r['foot_y_ft']):.1f})"
            )
    return "\n".join(out) if out else "  skaters: none near event"


def _event_neighbors(ev: pd.DataFrame, idx: int, span: int = 2) -> str:
    rows = []
    for j in range(max(0, idx - span), min(len(ev), idx + span + 1)):
        if j == idx:
            continue
        r = ev.iloc[j]
        rows.append(
            f"  ctx[{j}] {r.get('event')}/{r.get('subtype') or '-'} {r.get('team')} t={float(r.get('t', 0)):.2f}"
        )
    return "\n".join(rows) if rows else "  ctx: none"


def build_prompt(cands: list[dict], ev: pd.DataFrame, pl: pd.DataFrame, pk: pd.DataFrame) -> str:
    """Render one adjudication batch: numbered candidates with trajectory context."""
    blocks = []
    for n, c in enumerate(cands):
        t = float(c.get("t", 0.0))
        if c.get("idx") is None:
            # Coverage-audit gap: no event row exists — judge from trajectory.
            kind = "missed shot" if c.get("kind") == "__missed_shot__" else "missed zone entry/exit"
            extra = ""
            if c.get("mph") is not None:
                extra = f" burst_mph={c['mph']} dur={c.get('dur', 0)}s"
            blocks.append(
                f"CANDIDATE {n} (why flagged: {c['reason']} — {kind} at "
                f"xy=({c.get('x', 0.0):.1f},{c.get('y', 0.0):.1f}){extra}):\n"
                f"  NO EVENT LOGGED at this time — decide if one is missing.\n"
                f"{_puck_path(pk, t, window=2.0)}\n"
                f"{_nearest_skaters(pl, t, float(c.get('x', 0.0)), float(c.get('y', 0.0)))}\n"
                f"{_event_neighbors(ev, _nearest_ev_idx(ev, t))}"
            )
            continue
        r = ev.iloc[c["idx"]]
        try:
            x0, y0 = float(r.get("x_ft", 0.0) or 0.0), float(r.get("y_ft", 0.0) or 0.0)
        except Exception:
            x0 = y0 = 0.0
        meta = _meta(r).replace("\n", " ")
        blocks.append(
            f"CANDIDATE {n} (why flagged: {c['reason']}):\n"
            f"  event={r.get('event')}/{r.get('subtype') or '-'} team={r.get('team')} t={t:.2f}s "
            f"xy=({x0:.1f},{y0:.1f}) seg=({r.get('x_start_ft')},{r.get('y_start_ft')})->({r.get('x_end_ft')},{r.get('y_end_ft')})\n"
            f"  meta: {meta}\n"
            f"{_puck_path(pk, t)}\n"
            f"{_nearest_skaters(pl, t, x0, y0)}\n"
            f"{_event_neighbors(ev, c['idx'])}"
        )
    return "Adjudicate these borderline event detections.\n\n" + "\n\n".join(blocks)


def _nearest_ev_idx(ev: pd.DataFrame, t: float) -> int:
    """Index of the event nearest in time (for context windowing)."""
    if not len(ev) or "t" not in ev.columns:
        return 0
    d = (ev["t"].astype(float) - t).abs()
    return int(d.idxmin())


def _extract_json(text: str) -> list[dict]:
    return _load_cve().extract_json_array(text)


def adjudicate_events(
    ev: pd.DataFrame,
    pl: pd.DataFrame,
    pk: pd.DataFrame,
    backend: str | None = None,
    model: str | None = None,
    max_n: int = MAX_CANDIDATES,
) -> tuple[pd.DataFrame, dict]:
    """Run borderline adjudication; returns (possibly-modified events, report)."""
    CVE = _load_cve()

    backend = backend or os.environ.get("QC_ADJUDICATE_BACKEND", "ollama")
    model = model or os.environ.get("QC_ADJUDICATE_MODEL", "qwen3:1.7b")
    report: dict = {
        "backend": backend, "model": model,
        "n_candidates": 0, "n_calls": 0, "n_verdicts": 0,
        "n_reclassify": 0, "n_drop": 0, "n_add": 0, "n_error": 0, "applied": [],
    }
    if not len(ev):
        return ev, report

    missed = find_missed_candidates(ev, pk, max_n=max(2, max_n // 3))
    report["n_missed_gaps"] = len(missed)
    cands = select_borderline(ev, pk=pk, max_n=max_n, missed=missed)
    report["n_candidates"] = len(cands)
    if not cands:
        return ev, report

    # Key verdicts by candidate slot in `cands` — missed candidates share
    # idx=None and would collide under an events-index key.
    verdicts: dict[int, dict] = {}
    for b0 in range(0, len(cands), BATCH_SIZE):
        batch = cands[b0:b0 + BATCH_SIZE]
        batch_pos = {n: b0 + n for n in range(len(batch))}
        try:
            text = CVE.call_backend(
                build_prompt(batch, ev, pl, pk),
                backend,
                model,
                system=SYSTEM_PROMPT,
            )
            report["n_calls"] += 1
            arr = _extract_json(text)
            for v in arr:
                if not isinstance(v, dict):
                    continue
                n = v.get("i")
                if isinstance(n, int) and n in batch_pos:
                    verdicts[batch_pos[n]] = v
        except Exception as e:
            report["n_error"] += 1
            report.setdefault("errors", []).append(str(e)[:200])

    report["n_verdicts"] = len(verdicts)
    if not verdicts:
        return ev, report

    ev_adj = ev.copy()
    drop_idx = []
    add_rows = []
    for pos, v in verdicts.items():
        c = cands[pos]
        verdict = str(v.get("verdict", "keep")).lower()
        conf = float(v.get("confidence", 0.0) or 0.0)
        note = str(v.get("note", ""))[:120]

        if c.get("idx") is None:
            # Coverage-audit candidate: only "add" or "reject" are meaningful.
            entry = {
                "idx": None, "t": float(c.get("t", 0.0)), "kind": c.get("kind"),
                "reason": c.get("reason"), "verdict": verdict,
                "confidence": conf, "note": note, "applied": False,
            }
            if verdict == "add" and conf >= MIN_ADD_CONF:
                new_ev = str(v.get("event") or "")
                new_tm = str(v.get("team") or "")
                # GOAL truth is owned by scorebug reconcile + tracked crossing —
                # an LLM-proposed goal has no trajectory evidence to verify.
                if new_ev == "GOAL":
                    entry["note"] = (note + " | rejected: GOAL adds not allowed").strip(" |")
                    report["applied"].append(entry)
                    continue
                if new_ev not in VALID_EVENTS:
                    entry["note"] = (note + f" | rejected: unknown event {new_ev!r}").strip(" |")
                    report["applied"].append(entry)
                    continue
                # Dedupe: don't add an event type already logged within 1.0s.
                t_add = float(c["t"])
                if len(ev_adj) and "t" in ev_adj.columns:
                    dup = ev_adj[
                        (ev_adj["event"].astype(str) == new_ev)
                        & ((ev_adj["t"].astype(float) - t_add).abs() <= 1.0)
                    ]
                    if len(dup):
                        entry["note"] = (note + " | rejected: duplicate near existing event").strip(" |")
                        report["applied"].append(entry)
                        continue
                if new_ev and new_tm in ("HOME", "AWAY"):
                    nan = float("nan")
                    add_rows.append({
                        "frame": int(round(float(c["t"]) * 60)),
                        "t": round(float(c["t"]), 3),
                        "event": new_ev,
                        "subtype": str(v.get("subtype") or ""),
                        "team": new_tm, "track_id": -1,
                        "x_ft": round(float(c.get("x", nan)), 1) if c.get("x") is not None else nan,
                        "y_ft": round(float(c.get("y", nan)), 1) if c.get("y") is not None else nan,
                        "x_start_ft": nan, "y_start_ft": nan,
                        "x_end_ft": nan, "y_end_ft": nan,
                        "meta": f"synth=llm_gap_audit,adj=llm,src={c.get('reason')}",
                    })
                    entry["applied"] = True
                    entry["new_event"] = new_ev
                    report["n_add"] += 1
            report["applied"].append(entry)
            continue

        idx = c["idx"]
        orig = ev_adj.loc[idx]
        entry = {
            "idx": int(idx), "t": float(orig.get("t", 0.0)),
            "event": str(orig.get("event", "")), "subtype": str(orig.get("subtype", "")),
            "team": str(orig.get("team", "")), "verdict": verdict,
            "confidence": conf, "note": note,
            "applied": False,
        }
        if verdict == "drop" and conf >= MIN_DROP_CONF:
            drop_idx.append(idx)
            entry["applied"] = True
            report["n_drop"] += 1
        elif verdict == "reclassify" and conf >= MIN_RECLASSIFY_CONF:
            new_ev = str(v.get("event") or orig.get("event") or "")
            if new_ev not in VALID_EVENTS:
                entry["note"] = (note + f" | rejected: unknown event {new_ev!r}").strip(" |")
                report["applied"].append(entry)
                continue
            new_sub = str(v.get("subtype") or orig.get("subtype") or "")
            new_tm = str(v.get("team") or orig.get("team") or "")
            if new_tm not in ("HOME", "AWAY"):
                new_tm = str(orig.get("team", ""))
            old_meta = _meta(orig)
            ev_adj.at[idx, "meta"] = (old_meta + "," if old_meta else "") + "adj=llm"
            if new_ev and new_ev != str(orig.get("event", "")):
                ev_adj.at[idx, "event"] = new_ev
            if new_sub and new_sub != str(orig.get("subtype", "")):
                ev_adj.at[idx, "subtype"] = new_sub
            if new_tm != str(orig.get("team", "")):
                ev_adj.at[idx, "team"] = new_tm
            entry.update({"new_event": new_ev, "new_subtype": new_sub, "new_team": new_tm})
            entry["applied"] = True
            report["n_reclassify"] += 1
        report["applied"].append(entry)

    if drop_idx:
        ev_adj = ev_adj.drop(index=drop_idx)
    if add_rows:
        ev_adj = pd.concat([ev_adj, pd.DataFrame(add_rows)], ignore_index=True)
    if drop_idx or add_rows:
        ev_adj = ev_adj.sort_values(["t", "frame"]).reset_index(drop=True)
    report["n_changed"] = report["n_reclassify"] + report["n_drop"] + report["n_add"]
    return ev_adj, report


def main() -> int:
    """CLI: adjudicate an events.csv against players/pucks CSVs."""
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--events", required=True)
    ap.add_argument("--players", required=True)
    ap.add_argument("--pucks", required=True)
    ap.add_argument("--backend", default=os.environ.get("QC_ADJUDICATE_BACKEND", "ollama"))
    ap.add_argument("--model", default=os.environ.get("QC_ADJUDICATE_MODEL", "qwen3:1.7b"))
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    ev = pd.read_csv(args.events)
    pl = pd.read_csv(args.players)
    pk = pd.read_csv(args.pucks)
    ev_adj, report = adjudicate_events(ev, pl, pk, backend=args.backend, model=args.model)
    out = args.out or str(Path(args.events).with_name("events_adjudicated.csv"))
    ev_adj.to_csv(out, index=False)
    Path(out).with_name("adjudication_report.json").write_text(json.dumps(report, indent=2, default=str))
    print(json.dumps({k: report.get(k) for k in ("n_candidates", "n_missed_gaps", "n_calls", "n_verdicts", "n_reclassify", "n_drop", "n_add", "n_error", "n_changed")}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
