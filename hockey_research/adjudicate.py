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
- Be conservative: borderline geometry means you should usually keep with
  moderate confidence, not reclassify on a hunch.
- Synthesized events (meta contains synth=) came from fallback detectors on
  uncalibrated/replay footage — judge them on the trajectory evidence alone."""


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
    if ev == "GOAL":
        return "goal_call"
    if _is_synth(r):
        return "synthesized"
    if ev == "PUCK_BATTLE":
        return "puck_battle_winner"
    if ev == "TURNOVER":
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
    return None


def select_borderline(ev: pd.DataFrame, max_n: int = MAX_CANDIDATES) -> list[dict]:
    """Pick the events worth adjudicating, priority-ordered."""
    if not len(ev):
        return []
    cands = []
    for i, r in ev.iterrows():
        reason = _borderline_reason(r)
        if reason is None:
            continue
        pri = _PRIORITY.get(str(r.get("event", "")), 9)
        cands.append({"idx": int(i), "reason": reason, "pri": pri, "t": float(r.get("t", 0.0))})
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
        r = ev.iloc[c["idx"]]
        t = float(r.get("t", 0.0))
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


def _extract_json(text: str) -> list[dict]:
    import claude_verify_events as CVE

    return CVE.extract_json_array(text)


def adjudicate_events(
    ev: pd.DataFrame,
    pl: pd.DataFrame,
    pk: pd.DataFrame,
    backend: str | None = None,
    model: str | None = None,
    max_n: int = MAX_CANDIDATES,
) -> tuple[pd.DataFrame, dict]:
    """Run borderline adjudication; returns (possibly-modified events, report)."""
    import claude_verify_events as CVE

    backend = backend or os.environ.get("QC_ADJUDICATE_BACKEND", "ollama")
    model = model or os.environ.get("QC_ADJUDICATE_MODEL", "qwen3:1.7b")
    report: dict = {
        "backend": backend, "model": model,
        "n_candidates": 0, "n_calls": 0, "n_verdicts": 0,
        "n_reclassify": 0, "n_drop": 0, "n_error": 0, "applied": [],
    }
    if not len(ev):
        return ev, report

    cands = select_borderline(ev, max_n=max_n)
    report["n_candidates"] = len(cands)
    if not cands:
        return ev, report

    verdicts: dict[int, dict] = {}
    for b0 in range(0, len(cands), BATCH_SIZE):
        batch = cands[b0:b0 + BATCH_SIZE]
        try:
            if backend == "ollama":
                text = CVE.call_ollama(build_prompt(batch, ev, pl, pk), model, system=SYSTEM_PROMPT)
            elif backend == "github":
                text = CVE.call_github(build_prompt(batch, ev, pl, pk), model)
            else:
                text = CVE.call_backend(build_prompt(batch, ev, pl, pk), backend, model, system=SYSTEM_PROMPT)
            report["n_calls"] += 1
            arr = _extract_json(text)
            for v in arr:
                if not isinstance(v, dict):
                    continue
                n = v.get("i")
                if isinstance(n, int) and 0 <= n < len(batch):
                    verdicts[batch[n]["idx"]] = v
        except Exception as e:
            report["n_error"] += 1
            report.setdefault("errors", []).append(str(e)[:200])

    report["n_verdicts"] = len(verdicts)
    if not verdicts:
        return ev, report

    ev_adj = ev.copy()
    drop_idx = []
    for idx, v in verdicts.items():
        verdict = str(v.get("verdict", "keep")).lower()
        conf = float(v.get("confidence", 0.0) or 0.0)
        orig = ev_adj.loc[idx]
        entry = {
            "idx": int(idx), "t": float(orig.get("t", 0.0)),
            "event": str(orig.get("event", "")), "subtype": str(orig.get("subtype", "")),
            "team": str(orig.get("team", "")), "verdict": verdict,
            "confidence": conf, "note": str(v.get("note", ""))[:120],
            "applied": False,
        }
        if verdict == "drop" and conf >= MIN_DROP_CONF:
            drop_idx.append(idx)
            entry["applied"] = True
            report["n_drop"] += 1
        elif verdict == "reclassify" and conf >= MIN_RECLASSIFY_CONF:
            new_ev = str(v.get("event") or orig.get("event") or "")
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
        ev_adj = ev_adj.drop(index=drop_idx).reset_index(drop=True)
    report["n_changed"] = report["n_reclassify"] + report["n_drop"]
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
    print(json.dumps({k: report[k] for k in ("n_candidates", "n_calls", "n_verdicts", "n_reclassify", "n_drop", "n_error", "n_changed")}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
