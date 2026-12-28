#!/usr/bin/env python3
"""Aggregate per-window qc-replay analytics into a full-game per-team report.

Each qc-replay window produces analytics.json (46 metrics/team), events.csv,
scorebug_truth.json and a qc_replay_report.json entry. This merges N windows
of the same game into one game-level view:

  * count/xG/time metrics  -> summed across windows
  * ratio metrics          -> recomputed from summed components (never averaged)
  * mean-gap metrics       -> weighted by their event counts
  * QC layer               -> per-window status table + totals (events, goals,
                              scorebug recoveries, freeze windows, stoppage
                              events, hard flags, calibrated coverage)
  * events.csv             -> concatenated with window time offsets into one
                              game-length play log

Usage:
    python -m hockey_research.qc_replay_aggregate /path/to/windows_root \
        --out game_metrics.json --events-out game_events.csv

windows_root may be a dir containing one subdir per window (each holding
analytics.json / events.csv / qc_replay_report.json or a report json), or a
list of dirs via repeated --window.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

# Metrics that sum across windows.
SUM_KEYS = [
    "goals", "shots", "sog", "shots_wide", "shots_blocked",
    "hd_shots", "md_shots", "ld_shots",
    "xG", "hd_xg", "md_xg", "ld_xg",
    "passes_completed", "pass_intercepts", "royal_road_passes",
    "one_timers", "rebound_shots", "goalie_screens", "entry_denials",
    "dump_recoveries", "hd_turnovers_forced",
    "turnovers_forced", "turnovers_committed",
    "zone_entries_carry", "zone_entries_dump",
    "zone_exits_carry", "zone_exits_clear", "zone_exits_contested",
    "possession_s", "oz_time_s", "nz_time_s", "dz_time_s",
]
# Derived (recomputed, not stored per-window sums).
DERIVED_KEYS = ["fenwick"]
# Recomputed from summed components.
RATIO_KEYS = [
    "pass_completion_pct", "corsi_for_pct", "fenwick_for_pct", "xg_share_pct",
    "xg_per_shot", "controlled_entry_pct", "controlled_exit_pct",
    "ozone_share_pct", "possession_pct",
]
# Weighted means — weight = count of underlying observations (approx: entries).
WEIGHTED_KEYS = ["avg_pass_len_ft", "avg_entry_gap_ft", "avg_oz_gap_ft"]
SUMMARY_SUM_KEYS = [
    "live_calibrated_s", "tracked_puck_s", "assigned_possession_s",
    "loose_puck_s", "total_shifts",
]


def _num(v) -> float:
    try:
        return float(v)
    except (TypeError, ValueError):
        return 0.0


def _find_reports(root: Path) -> list[dict]:
    """Collect per-window report entries + their dirs.

    Each window dir may hold qc_replay_report.json (single-window file written
    by older runs) or be referenced by a top-level report. Returns
    [{window, dir, report}].
    """
    out = []
    for d in sorted(p for p in root.iterdir() if p.is_dir()):
        rep = None
        for cand in (d / "qc_replay_report.json", d / "report.json"):
            if cand.exists():
                try:
                    rep = json.loads(cand.read_text())
                except Exception:
                    rep = None
                break
        an = d / "analytics.json"
        if rep is None and an.exists():
            rep = {"window": d.name, "status": "ok"}
        if rep is None and not an.exists():
            continue
        entry = rep if isinstance(rep, dict) and "reports" not in rep else None
        reports = rep.get("reports") if isinstance(rep, dict) else None
        if reports:
            for r in reports:
                rr = dict(r)
                # point each entry at its window subdir (e.g. "3000-3300")
                w = str(rr.get("window") or "")
                sub = root / w
                rr["dir"] = str(sub if sub.is_dir() else d)
                out.append(rr)
        elif entry:
            entry.setdefault("dir", str(d))
            out.append(entry)
    return out


def _window_dir(report: dict, root: Path) -> Path | None:
    d = report.get("dir")
    if d:
        p = Path(d)
        return p if p.is_dir() else None
    # fall back: match window key 'start-end' to a subdir name
    w = str(report.get("window") or "")
    for p in root.iterdir():
        if p.is_dir() and (p.name == w or p.name.replace("-", "_") == w.replace("-", "_")):
            return p
    return None


def aggregate(windows: list[dict], root: Path) -> dict:
    teams: dict[str, dict] = {}
    summary = {k: 0.0 for k in SUMMARY_SUM_KEYS}
    skater_ids: set[str] = set()
    qc_rows = []
    events_frames = []
    merged_events = []

    for rep in windows:
        d = _window_dir(rep, root)
        an_path = d / "analytics.json" if d else None
        an = json.loads(an_path.read_text()) if an_path and an_path.exists() else None
        sb = rep.get("scorebug") or {}
        qc_rows.append({
            "window": rep.get("window"),
            "status": rep.get("status"),
            "n_events": rep.get("n_events"),
            "n_goals": rep.get("n_goals"),
            "n_hard_flags": rep.get("n_hard_flags"),
            "calibrated_frac": rep.get("calibrated_frac"),
            "live_s": rep.get("live_s"),
            "sb_changes": sb.get("n_changes"),
            "sb_added": sb.get("n_added"),
            "freeze_windows": len(sb.get("freeze_windows") or []),
            "stoppage_events": rep.get("stoppage_events"),
        })
        if an:
            sm = an.get("summary") or {}
            for k in SUMMARY_SUM_KEYS:
                summary[k] += _num(sm.get(k))
            for side, tm in (an.get("teams") or {}).items():
                agg = teams.setdefault(side, {k: 0.0 for k in SUM_KEYS + DERIVED_KEYS})
                agg.setdefault("_weights", {})
                for k in SUM_KEYS:
                    agg[k] += _num(tm.get(k))
                for k in DERIVED_KEYS:
                    agg[k] += _num(tm.get(k))
                for k in WEIGHTED_KEYS:
                    w = _num(tm.get("passes_completed")) if k == "avg_pass_len_ft" else _num(tm.get("zone_entries_carry")) + _num(tm.get("zone_entries_dump"))
                    agg["_weights"][k] = agg["_weights"].get(k, 0.0) + w
                    wsum = agg.setdefault("_wsum", {})
                    wsum[k] = wsum.get(k, 0.0) + _num(tm.get(k)) * w
                for s in (an.get("skaters") or {}):
                    skater_ids.add(f"{side}:{s}")
        # merge events with window offset
        ev_path = d / "events.csv" if d else None
        if ev_path and ev_path.exists():
            try:
                ev = pd.read_csv(ev_path)
                if len(ev):
                    w0 = _window_start(rep)
                    ev = ev.copy()
                    ev["t"] = ev["t"].astype(float) + w0
                    if "frame" in ev:
                        ev["frame"] = ev["frame"].astype(float)
                    merged_events.append(ev)
            except Exception:
                pass

    # recompute ratios
    for side, agg in teams.items():
        fen = agg["sog"] + agg["shots_wide"]
        tot_shots = sum(t["shots"] for t in teams.values()) or 1e-6
        tot_fen = sum(t["sog"] + t["shots_wide"] for t in teams.values()) or 1e-6
        tot_xg = sum(t["xG"] for t in teams.values()) or 1e-6
        tot_oz = sum(t["oz_time_s"] for t in teams.values()) or 1e-6
        tot_poss = sum(t["possession_s"] for t in teams.values()) or 1e-6
        comp, intr = agg["passes_completed"], agg["pass_intercepts"]
        n_ent = agg["zone_entries_carry"] + agg["zone_entries_dump"]
        n_ext = agg["zone_exits_carry"] + agg["zone_exits_clear"]
        agg["fenwick"] = fen
        agg["pass_completion_pct"] = round(100 * comp / max(comp + intr, 1), 1) if comp + intr else 0.0
        agg["corsi_for_pct"] = round(100 * agg["shots"] / tot_shots, 1)
        agg["fenwick_for_pct"] = round(100 * fen / tot_fen, 1)
        agg["xg_share_pct"] = round(100 * agg["xG"] / tot_xg, 1)
        agg["xg_per_shot"] = round(agg["xG"] / fen, 3) if fen else 0.0
        agg["controlled_entry_pct"] = round(100 * agg["zone_entries_carry"] / n_ent, 1) if n_ent else 0.0
        agg["controlled_exit_pct"] = round(100 * agg["zone_exits_carry"] / n_ext, 1) if n_ext else 0.0
        agg["ozone_share_pct"] = round(100 * agg["oz_time_s"] / tot_oz, 1) if tot_oz else 0.0
        agg["possession_pct"] = round(100 * agg["possession_s"] / tot_poss, 1) if tot_poss else 0.0
        wsum = agg.pop("_wsum", {})
        weights = agg.pop("_weights", {})
        for k in WEIGHTED_KEYS:
            w = weights.get(k, 0.0)
            agg[k] = round(wsum.get(k, 0.0) / w, 1) if w else None
        for k in SUM_KEYS + DERIVED_KEYS + RATIO_KEYS + WEIGHTED_KEYS:
            if isinstance(agg.get(k), float):
                agg[k] = round(agg[k], 3)

    if merged_events:
        all_ev = pd.concat(merged_events, ignore_index=True).sort_values("t")
    else:
        all_ev = pd.DataFrame()

    return {
        "n_windows": len(windows),
        "windows_qc": qc_rows,
        "teams": teams,
        "summary": {k: round(v, 2) for k, v in summary.items()},
        "unique_roster_slots_seen": len(skater_ids),
        "n_merged_events": int(len(all_ev)),
        "events": all_ev,
    }


def _window_start(rep: dict) -> float:
    w = rep.get("window")
    if isinstance(w, str) and "-" in w:
        try:
            return float(w.split("-", 1)[0])
        except ValueError:
            pass
    wins = rep.get("_windows")
    return 0.0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("root", help="dir of per-window output dirs")
    ap.add_argument("--window", action="append", default=[], help="explicit window dir (repeatable)")
    ap.add_argument("--out", default="game_metrics.json")
    ap.add_argument("--events-out", default="game_events.csv")
    args = ap.parse_args()

    root = Path(args.root)
    reports = _find_reports(root)
    if args.window:
        reports = [{"window": Path(w).name, "dir": str(Path(w)), "status": "ok"}
                   for w in args.window]
    if not reports:
        print("no window reports found", file=sys.stderr)
        return 1

    game = aggregate(reports, root)
    Path(args.out).write_text(json.dumps(
        {k: v for k, v in game.items() if k != "events"}, indent=2, default=str))
    if len(game["events"]):
        game["events"].to_csv(args.events_out, index=False)
    print(f"aggregated {game['n_windows']} windows -> {args.out} "
          f"({game['n_merged_events']} events)")
    for r in game["windows_qc"]:
        print(f"  {r['window']}: {r['status']} ev={r['n_events']} goals={r['n_goals']} "
              f"cal={r['calibrated_frac']} live_s={r['live_s']} sb+={r['sb_added']}")
    for side, tm in game["teams"].items():
        print(f"  {side}: G{tm['goals']} S{tm['shots']} SOG{tm['sog']} xG{tm['xG']:.2f} "
              f"poss{tm['possession_pct']}%")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
