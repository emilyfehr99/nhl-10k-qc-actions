#!/usr/bin/env python3
"""Find every CPB-relevant cache missing sticks and export when video+H exist.

Also copies sticks from a sibling cache with the same clip id when frames overlap,
and writes pixel_puck_cues.json when a video is available.
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "hockey_research"))

from eval_puck_belief_gaps import WEIGHTS_RUNS, QC_TMP, EXTRA_CACHE_ROOTS


def _all_caches() -> list[Path]:
    out, seen = [], set()
    for root in [WEIGHTS_RUNS, QC_TMP, *EXTRA_CACHE_ROOTS]:
        r = Path(root)
        if not r.exists():
            continue
        for pk in r.rglob("pucks.csv"):
            c = pk.parent
            k = str(c.resolve())
            if k in seen:
                continue
            seen.add(k)
            out.append(c)
    return out


def _clip_key(name: str) -> str:
    import re
    m = re.search(r"(\d{10,})", name)
    return m.group(1) if m else name


def _find_video(cache: Path) -> Path | None:
    name = cache.name if cache.name != "cache" else cache.parent.name
    key = _clip_key(name)
    # Exact known mappings first
    known = {
        "2026020098_141": WEIGHTS_RUNS / "crosby_malkin_202627" / "crosby_2026020098_141.mp4",
        "crosby_ot_gwg_20261206_cache": WEIGHTS_RUNS / "crosby_malkin_202627" / "crosby_ot_gwg_20261206_raw.mp4",
        "crosby_ot_gwg_20261206_cache_v2": WEIGHTS_RUNS / "crosby_malkin_202627" / "crosby_ot_gwg_20261206_raw.mp4",
        "malkin_slot_20261016_cache": WEIGHTS_RUNS / "crosby_malkin_202627" / "malkin_slot_20261016_raw.mp4",
        "6382220522112": WEIGHTS_RUNS / "nhl_10k_qc" / "CHI_at_FLA_6382220522112" / "source.mp4",
        "6382219871112": Path("/tmp/qc_r3/CHI_at_FLA_6382219871112/source.mp4"),
        "6382220921112": Path("/tmp/qc_r3/CHI_at_FLA_6382220921112/source.mp4"),
    }
    for tok, cand in known.items():
        if tok in name or tok in str(cache):
            if cand.exists():
                return cand
    for fname in ("source.mp4", "clip.mp4", "video.mp4", "input.mp4"):
        if (cache / fname).exists():
            return cache / fname
    parent = cache.parent
    # Prefer mp4 whose stem appears in cache name
    cands = [p for p in list(parent.glob("*.mp4")) + list(cache.glob("*.mp4")) if p.exists()]
    scored = []
    for p in cands:
        if "overlay" in p.name.lower() and "raw" not in p.name.lower():
            continue
        score = 0
        if key and key in p.name:
            score += 10
        # strip _cache suffix for stem match
        stem = name.replace("_cache", "").replace("_v2", "")
        if stem and stem in p.stem:
            score += 20
        if "raw" in p.name.lower():
            score += 3
        scored.append((score, p))
    scored.sort(key=lambda x: -x[0])
    if scored and scored[0][0] > 0:
        return scored[0][1]
    search_roots = [
        Path("/tmp/qc_r3"),
        Path("/tmp/qc_r2"),
        WEIGHTS_RUNS / "nhl_10k_qc",
        WEIGHTS_RUNS / "crosby_malkin_202627",
    ]
    for root in search_roots:
        if not root.exists():
            continue
        for p in root.rglob("source.mp4"):
            if key and key in str(p):
                return p
        for p in root.rglob("*.mp4"):
            if key and key in p.name and "overlay" not in p.name.lower():
                return p
    return None


def _copy_sticks_from_sibling(cache: Path, all_caches: list[Path]) -> bool:
    if (cache / "sticks.json").exists():
        return False
    key = _clip_key(cache.name if cache.name != "cache" else cache.parent.name)
    best = None
    best_n = 0
    for c in all_caches:
        if c.resolve() == cache.resolve():
            continue
        st = c / "sticks.json"
        if not st.exists():
            continue
        ck = _clip_key(c.name if c.name != "cache" else c.parent.name)
        if ck != key:
            continue
        n = st.stat().st_size
        if n > best_n:
            best, best_n = st, n
    if best is None:
        return False
    shutil.copy2(best, cache / "sticks.json")
    cue = best.parent / "pixel_puck_cues.json"
    if cue.exists():
        shutil.copy2(cue, cache / "pixel_puck_cues.json")
    print(f"COPIED sticks ← {best} → {cache}")
    return True


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--export", action="store_true", help="Run YOLO stick export where needed")
    ap.add_argument("--pixel-cues", action="store_true", help="Compute pixel/flow cues when video exists")
    ap.add_argument("--max-frames", type=int, default=0)
    args = ap.parse_args()

    caches = _all_caches()
    print(f"CACHES scanned: {len(caches)}")

    missing, exportable, copied, blocked = [], [], [], []
    for cache in caches:
        has_s = (cache / "sticks.json").exists()
        has_h = (cache / "homographies.npz").exists()
        name = cache.name if cache.name != "cache" else cache.parent.name
        if has_s:
            continue
        missing.append(cache)
        if not has_h:
            blocked.append((name, "no H"))
            continue
        if _copy_sticks_from_sibling(cache, caches):
            copied.append(name)
            continue
        vid = _find_video(cache)
        if vid is None:
            blocked.append((name, "no video"))
            continue
        exportable.append((cache, vid))

    print(f"\nMissing sticks initially: {len(missing)}")
    print(f"Copied from sibling: {len(copied)} → {copied}")
    print(f"Exportable (H+video): {len(exportable)}")
    for c, v in exportable:
        print(f"  {c} ← {v}")
    print(f"Blocked: {len(blocked)}")
    for n, why in blocked:
        print(f"  {n}: {why}")

    if args.export:
        for cache, vid in exportable:
            cmd = [
                sys.executable,
                str(ROOT / "hockey_research" / "export_cache_sticks.py"),
                "--cache", str(cache),
                "--video", str(vid),
            ]
            if args.max_frames:
                cmd += ["--max-frames", str(args.max_frames)]
            print("RUN", " ".join(cmd), flush=True)
            subprocess.check_call(cmd)

    if args.pixel_cues:
        import numpy as np
        from export_cache_sticks import main as _  # noqa: F401
        import puck_pixel_flow as PPF

        for cache in caches:
            if not (cache / "sticks.json").exists():
                continue
            if not (cache / "homographies.npz").exists():
                continue
            if (cache / PPF.CUE_NAME).exists() and not args.export:
                continue
            vid = _find_video(cache)
            if vid is None:
                print(f"SKIP cues (no video): {cache}")
                continue
            sticks = json.loads((cache / "sticks.json").read_text())
            sticks_by_frame = {int(k): v for k, v in sticks.items()}
            Hraw = np.load(cache / "homographies.npz", allow_pickle=True)
            Hmap = {}
            for k in Hraw.files:
                if not k.startswith("H_"):
                    continue
                arr = np.asarray(Hraw[k], dtype=np.float64)
                if arr.shape == (3, 3):
                    Hmap[int(k.split("_", 1)[1])] = arr
            print(f"CUES {cache.name} video={vid.name}", flush=True)
            PPF.compute_cues_for_cache(
                cache, vid, sticks_by_frame, Hmap,
                max_frames=int(args.max_frames) if args.max_frames else 0,
            )


if __name__ == "__main__":
    main()
