"""Batch holdout gap-forecast audit for Continuous Puck Belief.

Loads every stick+H cache available (or up to --target-span), forecasts through
YOLO blackouts, scores vs reappear dets, and slices errors by rink geometry /
sticks / traffic. Caches without sticks.json are skipped — CPB mid-gap gates
need blades.

Usage:
  PYTHONPATH=hockey_research:$PYTHONPATH python3 hockey_research/eval_puck_belief_gaps.py
  PYTHONPATH=hockey_research:$PYTHONPATH python3 hockey_research/eval_puck_belief_gaps.py --out-dir cpb_gap_audit
"""
from __future__ import annotations

import argparse
import contextlib
import io
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "hockey_research"))

import puck_belief as PB  # noqa: E402

WEIGHTS_RUNS = Path("/Users/emilyfehr8/CascadeProjects/weights/hockey/runs")
QC_TMP = Path("/tmp/qc_actions_compare/new/nhl-10k-qc")
# Extra roots that often hold larger / alternate QC caches
EXTRA_CACHE_ROOTS = [
    Path("/tmp/qc_actions_compare/prev/nhl-10k-qc"),
    Path("/tmp/qc_r4"),
    Path("/tmp/qc_r3"),
    Path("/tmp/qc_r2"),
]
OUT_DIR = Path("/tmp/cpb_gap_audit")


def _clip_dedupe_key(name: str) -> str:
    """Dedupe key for alternate exports of the same clip.

    Prefer long broadcast/clip ids (≥11 digits, e.g. 6382220522112). Do NOT
    collapse on short game ids alone — that wrongly drops a full-game cache
    when a short goal slice of the same game is also present.
    """
    digits = "".join(ch if ch.isdigit() else " " for ch in name).split()
    long_ids = [d for d in digits if len(d) >= 11]
    if long_ids:
        return max(long_ids, key=len)
    return name


def _load_cache(cache: Path) -> dict | None:
    """Load a cache. Homographies optional when pucks already carry x_ft/y_ft.

    Cold truth: full-game caches (e.g. nhl_2025020495_full_game_v9) ship ice
    coords + players but no H/sticks — still valid for coast/gap holdout at 35k+
    frames. Stick/FOV enrichment is simply empty without H.
    """
    pk_p = cache / "pucks.csv"
    pl_p = cache / "players_tracked.csv"
    if not pl_p.exists():
        pl_p = cache / "players.csv"
    if not (pk_p.exists() and pl_p.exists()):
        return None
    pk = pd.read_csv(pk_p)
    pl = pd.read_csv(pl_p)
    if "foot_x_ft" not in pl.columns or "x_ft" not in pk.columns:
        return None
    Hmap: dict[int, np.ndarray] = {}
    H_p = cache / "homographies.npz"
    if H_p.exists():
        Hraw = np.load(H_p, allow_pickle=True)
        for k in Hraw.files:
            if not k.startswith("H_"):
                continue
            arr = np.asarray(Hraw[k], dtype=np.float64)
            if arr.shape == (3, 3) and np.isfinite(arr).all():
                Hmap[int(k.split("_")[1])] = arr
    sticks: dict[int, list] = {}
    st_p = cache / "sticks.json"
    if st_p.exists():
        raw = json.loads(st_p.read_text())
        sticks = {int(k): v for k, v in raw.items()}
    res_map: dict[int, float] = {}
    meta_p = cache / "meta.json"
    if meta_p.exists():
        try:
            meta = json.loads(meta_p.read_text())
            for fk, rv in (meta.get("res_map") or {}).items():
                if rv is not None and np.isfinite(float(rv)):
                    res_map[int(fk)] = float(rv)
        except Exception:
            pass
    fps = 59.94
    if "t" in pk.columns and len(pk) >= 2:
        d = pk.sort_values("frame")
        dt = float(d["t"].iloc[-1] - d["t"].iloc[0])
        df = float(d["frame"].iloc[-1] - d["frame"].iloc[0])
        if dt > 0.2 and df > 5:
            fps = float(df / dt)
    pixel_cues: dict[int, list] = {}
    cue_p = cache / "pixel_puck_cues.json"
    if cue_p.exists():
        try:
            import puck_pixel_flow as PPF
            pixel_cues = PPF.load_cues(cache)
        except Exception:
            pixel_cues = {}

    return {
        "cache": cache,
        "name": cache.name if cache.name != "cache" else cache.parent.name,
        "pk": pk,
        "pl": pl,
        "Hmap": Hmap,
        "sticks": sticks,
        "res_map": res_map,
        "fps": fps,
        "span": int(pk["frame"].max()) - int(pk["frame"].min()) + 1,
        "strong_n": int((pk["score"] >= 0.70).sum()),
        "pixel_cues": pixel_cues,
    }


def discover_caches(target_span: int = 10**9) -> list[dict]:
    """Accumulate unique stick-rich clips up to target_span (default: all).

    Sticks + H are required — blade/possession mid-gap gates are the product.
    No-stick / H-less full-game CSVs are excluded (coast-only holdout is not CPB).
    """
    cands: list[Path] = []
    roots = [WEIGHTS_RUNS, QC_TMP, *EXTRA_CACHE_ROOTS]
    for root in roots:
        if root.exists():
            cands += list(root.rglob("pucks.csv"))
    loaded = []
    seen = set()
    for pk_p in cands:
        cache = pk_p.parent
        key = str(cache.resolve())
        if key in seen:
            continue
        seen.add(key)
        info = _load_cache(cache)
        if info is None:
            continue
        if not info["sticks"]:
            continue
        if not info["Hmap"]:
            continue
        if info["strong_n"] < 12:
            continue
        loaded.append(info)
    # Prefer more stick frames + longer span; stick-rich already filtered
    loaded.sort(
        key=lambda x: (-len(x["sticks"]), -x["span"], -x["strong_n"]),
    )
    by_key: dict[str, dict] = {}
    for info in loaded:
        key = _clip_dedupe_key(info["name"])
        prev = by_key.get(key)
        if prev is None:
            by_key[key] = info
            continue
        # Keep denser sticks, then larger span
        if len(info["sticks"]) > len(prev["sticks"]) or (
            len(info["sticks"]) == len(prev["sticks"]) and info["span"] > prev["span"]
        ):
            by_key[key] = info
    ranked = sorted(
        by_key.values(),
        key=lambda x: (-len(x["sticks"]), -x["span"], -x["strong_n"]),
    )
    picked: list[dict] = []
    tot = 0
    for info in ranked:
        picked.append(info)
        tot += info["span"]
        if tot >= target_span:
            break
    return picked


def _H_near(Hmap: dict, frame: int) -> np.ndarray | None:
    if frame in Hmap:
        return Hmap[frame]
    for d in range(1, 6):
        if frame + d in Hmap:
            return Hmap[frame + d]
        if frame - d in Hmap:
            return Hmap[frame - d]
    return None


def _zone_tag(x: float, y: float) -> str:
    ax, ay = abs(x), abs(y)
    if ax >= 75.0 and ay <= 12.0:
        return "CREASE"
    if ay >= 34.0:
        return "BOARDS"
    if ax < 25.0:
        return "NZ"
    # camera-facing side often correlates with x sign in broadcast
    return "OZ_NEG_X" if x < 0 else "OZ_POS_X"


def enrich_gaps(gaps: pd.DataFrame, info: dict, frame_wh: tuple[int, int] = (1280, 720)) -> pd.DataFrame:
    """Attach geometry / stick / traffic tags to each holdout gap."""
    if gaps is None or not len(gaps):
        return gaps
    pl, sticks, Hmap, res_map = info["pl"], info["sticks"], info["Hmap"], info["res_map"]
    pl_by = {int(f): g for f, g in pl.groupby("frame")} if len(pl) else {}
    # last strong det position ≈ coast origin
    rows = []
    for _, g in gaps.iterrows():
        f0, f1 = int(g["f_last"]), int(g["f_next"])
        x_pred, y_pred = float(g["x_pred"]), float(g["y_pred"])
        x_true, y_true = float(g["x_true"]), float(g["y_true"])
        x_last = float(g["x_last"]) if "x_last" in g and np.isfinite(g.get("x_last", np.nan)) else x_pred
        y_last = float(g["y_last"]) if "y_last" in g and np.isfinite(g.get("y_last", np.nan)) else y_pred
        xm = 0.5 * (x_last + x_true)
        ym = 0.5 * (y_last + y_true)
        x_anchor, y_anchor = x_last, y_last
        zone = _zone_tag(xm, ym)
        side = "NEG_X" if xm < 0 else "POS_X"

        n_near = 0
        mid_f = (f0 + f1) // 2
        for ff in (f0, mid_f, f1):
            pf = pl_by.get(int(ff))
            if pf is None:
                continue
            sk = pf
            if "role_cid" in pf.columns:
                sk = pf[pf["role_cid"] == 4]
            if "foot_x_ft" not in sk.columns or not len(sk):
                continue
            d = np.hypot(
                sk["foot_x_ft"].to_numpy(dtype=float) - x_anchor,
                sk["foot_y_ft"].to_numpy(dtype=float) - y_anchor,
            )
            n_near = max(n_near, int((d <= 8.0).sum()))

        stick_near = False
        stick_min = 99.0
        if sticks:
            step = max(1, (f1 - f0) // 10 or 1)
            for ff in list(range(f0, f1 + 1, step)) + [f1]:
                H = _H_near(Hmap, int(ff))
                if H is None:
                    continue
                blades = PB._blade_points(sticks, int(ff), H, frame_wh)
                for bx, by, *_rest in blades:
                    d = min(
                        math.hypot(bx - x_anchor, by - y_anchor),
                        math.hypot(bx - x_true, by - y_true),
                        math.hypot(bx - xm, by - ym),
                    )
                    stick_min = min(stick_min, d)
                    if d <= 6.0:
                        stick_near = True
        res_vals = [res_map[f] for f in range(f0, f1 + 1) if f in res_map]
        med_res = float(np.median(res_vals)) if res_vals else float("nan")

        err = float(g["err_ft"])
        if err < 5:
            severity = "ok"
        elif err < 10:
            severity = "mild"
        elif err < 25:
            severity = "bad"
        else:
            severity = "severe"

        disp = float(g["disp_ft"]) if "disp_ft" in g and np.isfinite(g.get("disp_ft", np.nan)) else math.hypot(
            x_true - x_last, y_true - y_last
        )
        if "gap_kind" in g and isinstance(g["gap_kind"], str) and g["gap_kind"]:
            gap_kind = str(g["gap_kind"])
        elif disp < 12.0:
            gap_kind = "occlusion"
        elif disp >= 25.0:
            gap_kind = "play_change"
        else:
            gap_kind = "ambiguous"

        # Mid-gap FOV (zoom cue)
        fov_vals = []
        for ff in (f0, mid_f, f1):
            H = _H_near(Hmap, int(ff))
            fv = PB._fov_ft_from_H(H, frame_wh)
            if fv is not None:
                fov_vals.append(fv)
        med_fov = float(np.median(fov_vals)) if fov_vals else float("nan")

        row = dict(g)
        row.update({
            "clip": info["name"],
            "zone": zone,
            "side": side,
            "n_skaters_near8": n_near,
            "stick_near5": stick_near,  # name kept; threshold is 6ft
            "stick_min_ft": None if stick_min >= 99 else round(stick_min, 2),
            "med_residual_ft": None if not np.isfinite(med_res) else round(med_res, 3),
            "h_poor": bool(np.isfinite(med_res) and med_res >= 0.55),
            "traffic": n_near >= 3,
            "severity": severity,
            "disp_ft": round(disp, 3),
            "gap_kind": gap_kind,
            "med_fov_ft": None if not np.isfinite(med_fov) else round(med_fov, 1),
            "zoomed": bool(np.isfinite(med_fov) and med_fov < 62.0),
            "gap_bin": (
                "short_<0.5s" if float(g["gap_s"]) < 0.5
                else "med_0.5_1.5s" if float(g["gap_s"]) < 1.5
                else "long_>=1.5s"
            ),
        })
        rows.append(row)
    return pd.DataFrame(rows)


def slice_report(df: pd.DataFrame) -> dict:
    """Common-issue slices ranked by median error."""
    if df is None or not len(df):
        return {}

    def agg(sub: pd.DataFrame) -> dict:
        if not len(sub):
            return {"n": 0}
        return {
            "n": int(len(sub)),
            "median_err_ft": round(float(sub["err_ft"].median()), 2),
            "p90_err_ft": round(float(sub["err_ft"].quantile(0.9)), 2),
            "frac_beat_coast": round(float(sub["beat_coast"].mean()), 3),
            "frac_lt_10ft": round(float((sub["err_ft"] < 10).mean()), 3),
        }

    slices = {
        "ALL": agg(df),
        **{f"gap/{b}": agg(df[df["gap_bin"] == b]) for b in df["gap_bin"].unique()},
        **(
            {f"kind/{k}": agg(df[df["gap_kind"] == k]) for k in sorted(df["gap_kind"].unique())}
            if "gap_kind" in df.columns else {}
        ),
        **{f"zone/{z}": agg(df[df["zone"] == z]) for z in sorted(df["zone"].unique())},
        **{f"side/{s}": agg(df[df["side"] == s]) for s in sorted(df["side"].unique())},
        "stick_near5/True": agg(df[df["stick_near5"] == True]),  # noqa: E712
        "stick_near5/False": agg(df[df["stick_near5"] == False]),  # noqa: E712
        "traffic/True": agg(df[df["traffic"] == True]),  # noqa: E712
        "traffic/False": agg(df[df["traffic"] == False]),  # noqa: E712
        "h_poor/True": agg(df[df["h_poor"] == True]),  # noqa: E712
        "h_poor/False": agg(df[df["h_poor"] == False]),  # noqa: E712
        "zoomed/True": agg(df[df["zoomed"] == True]) if "zoomed" in df.columns else {"n": 0},  # noqa: E712
        "zoomed/False": agg(df[df["zoomed"] == False]) if "zoomed" in df.columns else {"n": 0},  # noqa: E712
    }
    # rank issue slices (n>=5) by median err
    ranked = sorted(
        [(k, v) for k, v in slices.items() if k != "ALL" and v.get("n", 0) >= 5],
        key=lambda kv: -kv[1]["median_err_ft"],
    )
    return {"slices": slices, "worst_slices": ranked[:12]}


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="CPB holdout gap-forecast audit")
    ap.add_argument(
        "--target-span",
        type=int,
        default=10**9,
        help="Max unique stick+H frame-span to accumulate (default: all available)",
    )
    ap.add_argument(
        "--out-dir",
        type=Path,
        default=OUT_DIR,
        help=f"Output directory (default {OUT_DIR})",
    )
    args = ap.parse_args(argv)
    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    caches = discover_caches(int(args.target_span))
    span = int(sum(c["span"] for c in caches))
    print(f"CACHES ({len(caches)}, span={span}, target={int(args.target_span)}):")
    for c in caches:
        h_n = len(c["Hmap"])
        print(
            f"  {c['span']:5d}f  strong={c['strong_n']:4d}  sticks={bool(c['sticks'])}  "
            f"H={h_n:4d}  {c['name']}"
        )
    print(
        f"NOTE: stick+H only — no-stick caches excluded. "
        f"Covered {span} unique frames across {len(caches)} clips."
    )

    all_gaps = []
    for info in caches:
        seed = info["pk"]
        seed = seed.dropna(subset=["x_ft", "y_ft"])
        seed = seed[seed["score"] >= 0.70].copy()
        if len(seed) < 4:
            continue
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            gaps = PB.evaluate_gap_forecasts(
                seed,
                players_df=info["pl"],
                sticks_by_frame=info["sticks"],
                H_i2f_map=info["Hmap"],
                frame_wh=(1280, 720),
                fps=float(info["fps"]),
                min_gap_s=0.12,
                min_obs_score=0.70,
                res_map=info.get("res_map") or None,
                pixel_cues=info.get("pixel_cues") or None,
            )
        tagged = enrich_gaps(gaps, info)
        if tagged is not None and len(tagged):
            all_gaps.append(tagged)
            print(f"  → {info['name']}: {len(tagged)} gaps  med_err={tagged['err_ft'].median():.1f}ft")

    if not all_gaps:
        print("NO GAPS")
        return
    df = pd.concat(all_gaps, ignore_index=True)
    summary = PB.summarize_gap_forecasts(df)
    report = slice_report(df)
    report["summary"] = summary
    report["n_frames_span"] = int(sum(c["span"] for c in caches))
    report["n_caches"] = len(caches)
    report["target_span"] = int(args.target_span)
    report["clips"] = [c["name"] for c in caches]

    # improvement priorities from worst slices + severe examples
    severe = df[df["severity"].isin(["bad", "severe"])].sort_values("err_ft", ascending=False)
    report["top_failures"] = severe.head(15)[
        ["clip", "t_last", "t_next", "gap_s", "err_ft", "coast_err_ft", "zone", "side",
         "stick_near5", "n_skaters_near8", "h_poor", "puck_mode", "severity"]
    ].to_dict(orient="records")

    priorities = []
    for key, st in report["worst_slices"]:
        if st["median_err_ft"] >= 8.0 and st["n"] >= 5:
            priorities.append({"slice": key, **st})
    report["priorities"] = priorities

    df.to_csv(out_dir / "gaps.csv", index=False)
    (out_dir / "report.json").write_text(json.dumps(report, indent=2, default=str))

    print("\n=== SUMMARY ===")
    print(json.dumps(summary, indent=2))
    # 90% target board
    def _pct10(mask) -> str:
        sub = df[mask]
        if not len(sub):
            return "n/a"
        return f"{(sub['err_ft'] < 10).mean():.0%}  n={len(sub)}  med={sub['err_ft'].median():.1f}ft"

    print("\n=== PATH TO 90% (<10ft) ===")
    print(f"  overall     {_pct10(df.index == df.index)}")
    print(f"  occlusion   {_pct10(df['gap_kind'] == 'occlusion')}")
    print(f"  short<0.5s  {_pct10(df['gap_s'] < 0.5)}")
    print(f"  play_change {_pct10(df['gap_kind'] == 'play_change')}")
    print(f"  ambiguous   {_pct10(df['gap_kind'] == 'ambiguous')}")
    print("\n=== OCCLUSION vs PLAY-CHANGE ===")
    for key in ("occlusion", "play_change", "ambiguous"):
        st = summary.get(key)
        if not st:
            continue
        print(
            f"  {key:12s}  n={st['n']:3d}  med={st['median_err_ft']:6.1f}ft  "
            f"coast={st['median_coast_err_ft']:6.1f}  <10ft={st['frac_err_lt_10ft']:.0%}  "
            f"beat_coast={st['frac_beat_coast']:.0%}"
        )
    print("\n=== WORST SLICES (n≥5) ===")
    for k, v in report["worst_slices"][:10]:
        print(f"  {k:22s}  n={v['n']:3d}  med={v['median_err_ft']:6.1f}ft  p90={v['p90_err_ft']:6.1f}  <10ft={v['frac_lt_10ft']:.0%}  beat_coast={v['frac_beat_coast']:.0%}")
    print("\n=== PRIORITIES ===")
    for p in priorities[:8]:
        print(f"  • {p['slice']}: med {p['median_err_ft']}ft over {p['n']} gaps")
    print(f"\nWrote {out_dir}/gaps.csv ({len(df)} gaps) and report.json")
    print(f"Frame span covered: {report['n_frames_span']}")


if __name__ == "__main__":
    main()
