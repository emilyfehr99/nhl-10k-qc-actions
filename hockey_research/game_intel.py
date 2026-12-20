#!/usr/bin/env python3
"""Game-intelligence layer: turns per-segment detector output into a
game-level report via GitHub Models.

Pipeline (all in the combine job, per game):
  events_all.csv + plan.json + qc_events/*_goalie_stats.json
    -> segment plays (code, deterministic)
    -> LLM play grading + goalie narrative (gpt-4o-mini, text)
    -> optional visual audit of goals/shot attempts (frames -> vision model)
    -> game_intel.json + visual_audit.csv

First principles: code measures geometry and segments time; the LLM only
interprets sequences it is shown. Nothing here invents stats.
"""
from __future__ import annotations

import argparse
import base64
import csv
import json
import math
import re
import subprocess
import sys
import urllib.request
from pathlib import Path

try:
    from hockey_research.claude_verify_events import (
        OPENAI_COMPAT_PROVIDERS, _chat_completions, call_backend, extract_json_array,
    )
except ImportError:  # flat sys.path (hockey_research on PYTHONPATH)
    from claude_verify_events import (
        OPENAI_COMPAT_PROVIDERS, _chat_completions, call_backend, extract_json_array,
    )

PLAY_GAP_S = 5.0

# Vision-capable default model per OpenAI-compatible provider.
VISION_MODELS = {
    "github": "openai/gpt-4o-mini",
    "gemini": "gemini-2.5-flash",
    "openrouter": "qwen/qwen2.5-vl-72b-instruct:free",
}

ANALYST_PROMPT = """You are an NHL video-analytics broadcaster grading automated play
sequences from a computer-vision tracker. Each PLAY is a timed sequence of
detected micro-events (zone entries/exits, passes, shots, hits, turnovers)
with rink coordinates in feet (x=-100..100 goal line to goal line, y=-25..25
boards). Events can be wrong or missing — use geometry and sequence logic.

For each play return ONE JSON object:
{"i": <play index>, "grade": <1-5 integer advisory>, "kind": "<breakout|cycle|rush|defensive_stand|special_teams|scramble|other>",
 "key_moment": <true|false>, "summary": "<<=140 char broadcast-style read>",
 "flags": ["short string", ...]}

Rules:
- kind: classify the sequence shape (breakout = D-zone exit to O-zone entry; cycle = sustained O-zone possession; rush = fast O-zone entry; defensive_stand = contained in own zone).
- key_moment=true only for goals, HD scoring chances, or game-swinging turnovers.
- flags: empty list if nothing notable; otherwise short strings noting contested exits miscounted as clean, impossible sequences, or standout individual effort.
- grade is advisory only — a deterministic grade is computed separately; still give your best 1-5 read.
- Respond ONLY with a JSON array, one object per input play, same order.
"""

GOALIE_PROMPT = """You are an NHL goalie analyst. Given measured per-segment goalie
features (computed deterministically from tracking data — trust the numbers,
interpret the hockey), write a scouting paragraph of at most 120 words per
team: crease depth discipline, lateral efficiency vs shot location, screen
traffic faced, post-to-post economy, and one biggest strength + one concern.
If a metric is null, do not invent it. Output JSON only:
{"HOME": "<paragraph>", "AWAY": "<paragraph>"}"""

VISION_PROMPT = """You are verifying computer-vision detections in an NHL broadcast.
The frame was captured at the timestamp of a claimed event. Judge ONLY what
the image shows.

Claimed event: {claim}

Respond ONLY with JSON: {{"verdict": "confirmed|false_positive|unclear",
"note": "<<=100 char reason>"}}"""


def load_events(path: Path) -> list[dict]:
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def segment_order(plan_path: Path, game_key: str) -> list[str]:
    plan = json.loads(plan_path.read_text())
    game = next((g for g in plan.get("games") or [] if g.get("key") == game_key), None)
    if game is None:
        return []
    return list(game.get("segments") or [])


def _f(v, default=float("nan")) -> float:
    try:
        x = float(v)
        return x if math.isfinite(x) else default
    except (TypeError, ValueError):
        return default


def segment_plays(rows: list[dict], seg_order: list[str]) -> list[dict]:
    """Group a game's events into plays. Boundary: FACEOFF, GOAL, or >5s gap."""
    rank = {k: i for i, k in enumerate(seg_order)}
    rows = sorted(rows, key=lambda r: (rank.get(r.get("game_id", ""), 999), _f(r.get("t"))))
    plays: list[dict] = []
    cur: list[dict] = []
    last_t: float | None = None
    last_seg = ""

    def flush():
        nonlocal cur
        if cur:
            plays.append({"events": cur})
            cur = []

    for r in rows:
        seg, t = r.get("game_id", ""), _f(r.get("t"), 0.0)
        ev = str(r.get("event", ""))
        boundary = (
            not cur
            or seg != last_seg
            or ev == "FACEOFF"
            or (last_t is not None and t - last_t > PLAY_GAP_S)
        )
        if boundary:
            flush()
        cur.append(r)
        last_t, last_seg = t, seg
        if ev == "GOAL":
            flush()
    flush()
    # Drop empty/trivial plays (single faceoff or single event with no action)
    plays = [p for p in plays if len(p["events"]) >= 2 or any(
        str(e.get("event")) in ("SHOT_ATTEMPT", "GOAL", "ZONE_ENTRY", "ZONE_EXIT") for e in p["events"]
    )]
    for i, p in enumerate(plays):
        p["i"] = i
        p["t0"] = _f(p["events"][0].get("t"), 0.0)
        p["t1"] = _f(p["events"][-1].get("t"), 0.0)
        p["seg"] = p["events"][0].get("game_id", "")
    return plays


def _event_tok(r: dict) -> str:
    ev, sub = str(r.get("event", "")), str(r.get("subtype", "") or "")
    meta = str(r.get("meta", "") or "")
    bits = [f"{ev}/{sub}" if sub else ev]
    for key in ("outcome", "xG", "v", "contested"):
        m = re.search(rf"{key}=([^,\s]+)", meta)
        if m:
            bits.append(f"{key}={m.group(1)}")
    x, y = _f(r.get("x_ft")), _f(r.get("y_ft"))
    if math.isfinite(x) and math.isfinite(y):
        bits.append(f"@({x:.0f},{y:.0f})")
    return " ".join(bits)


def play_text(play: dict) -> str:
    evs = play["events"]
    teams = sorted({str(e.get("team") or "") for e in evs if e.get("team")})
    head = (f"PLAY {play['i']} seg={play['seg']} "
            f"t={play['t0']:.0f}-{play['t1']:.0f}s dur={play['t1'] - play['t0']:.0f}s "
            f"n={len(evs)} teams={','.join(teams) or '-'}")
    toks = " | ".join(_event_tok(e) for e in evs[:14])
    if len(evs) > 14:
        toks += f" | ...+{len(evs) - 14}"
    return f"{head}\n  {toks}"


def heuristic_grade(play: dict) -> tuple[int, bool]:
    """Deterministic play grade (1-5) + key_moment flag from event content.

    Small local LLMs anchor to extremes on absolute scoring tasks, so the
    grade is computed here; the LLM only supplies kind/summary/flags.
    Scale: 5=goal, 4=HD chance (xG>=0.18 or SOG w/ xG>=0.10), 3=shot/possession
    progress, 2=routine or negative-but-contained (giveaway/intercept,
    contested exit), 1=reserved for confirmed disaster (unused: we cannot
    see the grade-A chance against in event data alone).
    """
    evs = play["events"]
    names = {str(e.get("event") or "") for e in evs}
    if "GOAL" in names:
        return 5, True
    best_xg, saw_shot, saw_sog = 0.0, False, False
    bad_turnover = contested = False
    for e in evs:
        ev, sub = str(e.get("event") or ""), str(e.get("subtype") or "")
        meta = str(e.get("meta") or "")
        if ev == "SHOT_ATTEMPT":
            saw_shot = True
            if "SOG" in sub or "SOG" in meta:
                saw_sog = True
            m = re.search(r"xG=([0-9.]+)", meta)
            if m:
                best_xg = max(best_xg, float(m.group(1)))
        elif ev == "TURNOVER" and sub in ("GIVEAWAY", "TAKEAWAY", "PASS_INTERCEPT"):
            bad_turnover = True
        if "contested=" in meta:
            contested = True
    if best_xg >= 0.18 or (saw_sog and best_xg >= 0.10):
        return 4, True
    if saw_shot or saw_sog:
        return 3, best_xg >= 0.10
    if bad_turnover or contested:
        return 2, False
    progressed = bool(names & {"ZONE_ENTRY", "ZONE_EXIT", "PASS_COMPLETE", "CARRY"})
    return (3 if progressed and len(evs) >= 3 else 2), False


def grade_plays(plays: list[dict], backend: str, model: str, batch_size: int = 20,
                max_calls: int = 0) -> tuple[list[dict], int]:
    """Grade plays in LLM batches. max_calls>0 caps LLM calls (0=unlimited).
    Returns (results, calls_used)."""
    results: list[dict] = []
    batches = [plays[i : i + batch_size] for i in range(0, len(plays), batch_size)]
    calls = 0
    for bi, batch in enumerate(batches):
        if max_calls and calls >= max_calls:
            break
        calls += 1
        prompt = (
            "Grade these NHL play sequences.\n\n"
            + "\n\n".join(play_text(p) for p in batch)
            + "\n\nReturn the JSON array of grades only."
        )
        try:
            text = call_backend(prompt, backend, model, system=ANALYST_PROMPT)
            verdicts = extract_json_array(text)
        except Exception:
            try:
                text = call_backend(prompt + "\n\nIMPORTANT: output ONLY the raw JSON array, no prose.",
                                    backend, model, system=ANALYST_PROMPT)
                verdicts = extract_json_array(text)
            except Exception as e:
                print(f"play batch {bi} failed: {e}", file=sys.stderr)
                verdicts = []
        by_i = {v.get("i"): v for v in verdicts if isinstance(v, dict)}
        llm_down = not verdicts  # whole batch failed -> flag plays honestly
        for p in batch:
            v = by_i.get(p["i"], {})
            grade, km = heuristic_grade(p)
            flags = [str(f)[:80] for f in (v.get("flags") or [])
                     if isinstance(f, str) and "detector artifact or hockey insight" not in f]
            if llm_down:
                flags.append("llm_unavailable: batch failed")
            results.append({
                "play": p["i"], "seg": p["seg"], "t0": round(p["t0"], 1), "t1": round(p["t1"], 1),
                "n_events": len(p["events"]),
                "grade": grade, "llm_grade": v.get("grade"), "kind": v.get("kind", ""),
                "key_moment": km or bool(v.get("key_moment")),
                "summary": (v.get("summary") or "")[:200],
                "flags": flags,
            })
        if (bi + 1) % 5 == 0:
            print(f"  graded {bi + 1}/{len(batches)} play batches", file=sys.stderr)
    # Plays beyond the call budget still get deterministic grades; the LLM
    # fields stay empty and the flag notes why.
    graded_ids = {r["play"] for r in results}
    for p in plays:
        if p["i"] not in graded_ids:
            grade, km = heuristic_grade(p)
            results.append({
                "play": p["i"], "seg": p["seg"], "t0": round(p["t0"], 1), "t1": round(p["t1"], 1),
                "n_events": len(p["events"]), "grade": grade, "llm_grade": None, "kind": "",
                "key_moment": km, "summary": "",
                "flags": ["ungraded: call budget exhausted"],
            })
    results.sort(key=lambda r: r["play"])
    return results, calls


def merge_goalie_stats(parts_dir: Path, seg_order: list[str]) -> dict:
    """Merge per-segment goalie_stats.json: sum counts, weighted-average rates."""
    acc: dict[str, dict] = {}
    weights: dict[str, dict] = {}
    for key in seg_order:
        hits = [p for p in parts_dir.rglob(f"{key}_goalie_stats.json")]
        if not hits:
            continue
        try:
            stats = json.loads(hits[0].read_text())
        except Exception:
            continue
        for tm, g in (stats.get("teams") or {}).items():
            a = acc.setdefault(tm, {})
            w = weights.setdefault(tm, {})
            n = max(1, int(g.get("shots_faced") or 0))
            for k, v in g.items():
                if v is None:
                    continue
                if isinstance(v, (int, float)):
                    if k in ("shots_faced", "goals_against", "goalie_tracks", "post_to_post_moves", "total_skate_ft"):
                        a[k] = a.get(k, 0) + v
                    else:
                        # rate-like: accumulate weighted by shots faced
                        a[k] = a.get(k, 0.0) + float(v) * n
                        w[k] = w.get(k, 0) + n
            a["_n"] = a.get("_n", 0) + n
    for tm, a in acc.items():
        n = max(1, a.pop("_n", 1))
        for k in list(a.keys()):
            if k in weights.get(tm, {}):
                a[k] = round(a[k] / weights[tm][k], 3)
        sf = a.get("shots_faced", 0)
        ga = a.get("goals_against", 0)
        a["save_pct_est"] = round(1.0 - ga / sf, 3) if sf else None
        a["path_ft_per_shot"] = round(a.get("total_skate_ft", 0) / sf, 0) if sf else None
    return {"teams": acc}


def goalie_narrative(stats: dict, backend: str, model: str) -> dict:
    if not stats.get("teams"):
        return {}
    prompt = "Measured goalie features:\n" + json.dumps(stats, indent=2)
    try:
        text = call_backend(prompt, backend, model, system=GOALIE_PROMPT)
        start = text.find("{")
        data, _ = json.JSONDecoder().raw_decode(text[start:]) if start >= 0 else ({}, 0)
        return data if isinstance(data, dict) else {}
    except Exception as e:
        print(f"goalie narrative failed: {e}", file=sys.stderr)
        return {}


def _ffprobe_duration(path: Path) -> float:
    proc = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration",
         "-of", "default=noprint_wrappers=1:nokey=1", str(path)],
        capture_output=True, text=True, timeout=60,
    )
    try:
        return float(proc.stdout.strip())
    except ValueError:
        return 0.0


def audit_candidates(rows: list[dict], max_audit: int) -> list[dict]:
    """GOALs (all) + top-xG SOGs, capped. Returns rows with seg/t/xG."""
    goals, sogs = [], []
    for r in rows:
        ev, sub = str(r.get("event", "")), str(r.get("subtype", "") or "")
        if ev == "GOAL":
            goals.append(r)
        elif ev == "SHOT_ATTEMPT" and "SOG" in sub:
            m = re.search(r"xG=([0-9.]+)", str(r.get("meta", "")))
            r["_xg"] = float(m.group(1)) if m else 0.0
            sogs.append(r)
    sogs.sort(key=lambda r: -r.get("_xg", 0.0))
    picked = goals + sogs[: max(0, max_audit - len(goals))]
    return picked[:max_audit]


def segment_offsets(plan_path: Path, game_key: str, parts_dir: Path) -> dict[str, tuple[float, Path]]:
    """seg_key -> (start offset in concatenated video, part mp4 path)."""
    order = segment_order(plan_path, game_key)
    files = {p.name.split("_")[0]: p for p in parts_dir.rglob("*.mp4") if "concat" not in p.name}
    offsets: dict[str, tuple[float, Path]] = {}
    off = 0.0
    for key in order:
        f = files.get(key)
        if f is None:
            continue
        offsets[key] = (off, f)
        off += _ffprobe_duration(f)
    return offsets


def grab_frame(mp4: Path, t: float, dest: Path) -> bool:
    proc = subprocess.run(
        ["ffmpeg", "-y", "-v", "error", "-ss", f"{max(0.0, t):.2f}", "-i", str(mp4),
         "-frames:v", "1", "-q:v", "4", str(dest)],
        capture_output=True, timeout=120,
    )
    return proc.returncode == 0 and dest.exists() and dest.stat().st_size > 2000


def _provider_token(backend: str) -> str:
    for env in OPENAI_COMPAT_PROVIDERS[backend][1]:
        tok = __import__("os").environ.get(env) or ""
        if tok:
            return tok
    return ""


def call_vision(image_b64: str, claim: str, backend: str, model: str) -> dict:
    """Send one frame + claim to a vision-capable chat model."""
    url, _envs, _d = OPENAI_COMPAT_PROVIDERS[backend]
    token = _provider_token(backend)
    if not token:
        return {"verdict": "error", "note": f"no token for {backend}"}
    messages = [{"role": "user", "content": [
        {"type": "text", "text": VISION_PROMPT.format(claim=claim)},
        {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{image_b64}"}},
    ]}]
    try:
        text = _chat_completions(url, token, model, messages, max_tokens=300, temperature=0)
        m = re.search(r"\{.*\}", text, re.DOTALL)
        return json.loads(m.group(0)) if m else {"verdict": "unclear", "note": text[:100]}
    except Exception as e:
        return {"verdict": "error", "note": str(e)[:100]}


def visual_audit(rows: list[dict], plan_path: Path, game_key: str, parts_dir: Path,
                 out_csv: Path, max_audit: int = 8, backend: str = "github",
                 vision_model: str = "", max_calls: int = 0) -> dict:
    """Grab a frame at each candidate event in the concatenated game video and
    ask the vision model to confirm the detection."""
    if backend not in OPENAI_COMPAT_PROVIDERS:
        return {"audited": 0, "verdicts": {}, "skipped": f"backend {backend} has no chat API"}
    if not _provider_token(backend):
        return {"audited": 0, "verdicts": {}, "skipped": f"no token for {backend}"}
    model = vision_model or VISION_MODELS.get(backend, "openai/gpt-4o-mini")
    offsets = segment_offsets(plan_path, game_key, parts_dir)
    if not offsets:
        return {"audited": 0, "verdicts": {}, "skipped": "no segment offsets"}
    # Full concatenated video produced by the combine step (clip runs produce
    # a single *_overlay.mp4 instead of *_full_overlay.mp4).
    vids = list(Path("nhl_10k_qc_overlays").glob("*_full_overlay.mp4")) or \
        sorted(Path("nhl_10k_qc_overlays").glob("*_overlay.mp4"))
    if not vids:
        return {"audited": 0, "verdicts": {}, "skipped": "no combined video"}
    full_mp4 = vids[0]

    tmp = Path("/tmp/visual_audit")
    tmp.mkdir(exist_ok=True)
    results = []
    calls = 0
    for i, r in enumerate(audit_candidates(rows, max_audit)):
        if max_calls and calls >= max_calls:
            break
        seg = str(r.get("game_id", ""))
        if seg not in offsets:
            continue
        off, _part = offsets[seg]
        t_abs = off + _f(r.get("t"), 0.0)
        # Prefer the full concatenated video for frame grabs (one seek per event).
        frame = tmp / f"audit_{i}.jpg"
        if not grab_frame(full_mp4, t_abs, frame):
            results.append({**{k: r.get(k, "") for k in ("game_id", "t", "event", "subtype", "team", "meta")},
                            "verdict": "error", "note": "frame grab failed"})
            continue
        b64 = base64.b64encode(frame.read_bytes()).decode()
        claim = (f"{r.get('event')}/{r.get('subtype') or '-'} team={r.get('team')} "
                 f"t={r.get('t')}s meta={str(r.get('meta') or '')[:120]}")
        calls += 1
        v = call_vision(b64, claim, backend, model)
        results.append({**{k: r.get(k, "") for k in ("game_id", "t", "event", "subtype", "team", "meta")},
                        "verdict": v.get("verdict", "error"), "note": (v.get("note") or "")[:200]})
        frame.unlink(missing_ok=True)
        print(f"  audit {i + 1}: {r.get('event')} -> {v.get('verdict')}", file=sys.stderr)

    if results:
        fields = ["game_id", "t", "event", "subtype", "team", "meta", "verdict", "note"]
        with open(out_csv, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            w.writerows(results)
    from collections import Counter
    stats = Counter(r["verdict"] for r in results)
    return {"audited": len(results), "llm_calls": calls, "verdicts": dict(stats),
            "backend": backend, "model": model}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--events", required=True, type=Path)
    ap.add_argument("--plan", required=True, type=Path)
    ap.add_argument("--game", required=True)
    ap.add_argument("--parts-dir", type=Path, default=Path("parts"))
    ap.add_argument("--out", type=Path, default=Path("game_intel.json"))
    ap.add_argument("--backend", default="github",
                    choices=["github", "gemini", "openrouter", "ollama"])
    ap.add_argument("--model", default="")
    ap.add_argument("--vision-model", default="")
    ap.add_argument("--batch-size", type=int, default=20)
    ap.add_argument("--max-audit", type=int, default=8)
    ap.add_argument("--max-calls", type=int, default=0,
                    help="total LLM call budget for this game (0=unlimited)")
    ap.add_argument("--goalie-json", type=Path, default=None,
                    help="pre-merged goalie stats JSON (backlog mode; skips parts scan)")
    ap.add_argument("--skip-vision", action="store_true")
    args = ap.parse_args()

    if not args.model:
        args.model = ("qwen3:1.7b" if args.backend == "ollama"
                      else VISION_MODELS.get(args.backend, "openai/gpt-4o-mini"))

    rows = load_events(args.events)
    seg_order = segment_order(args.plan, args.game)
    plays = segment_plays(rows, seg_order)
    print(f"{len(rows)} events -> {len(plays)} plays (game={args.game})", file=sys.stderr)

    # Budget order: goalie narrative (1 call) -> play grading -> vision audit.
    budget = args.max_calls
    llm_calls = 0

    goalie = (json.loads(args.goalie_json.read_text()) if args.goalie_json and args.goalie_json.exists()
              else merge_goalie_stats(args.parts_dir, seg_order))
    narrative = goalie_narrative(goalie, args.backend, args.model)
    llm_calls += 1  # narrative attempt counts against budget even on failure
    remaining = max(0, budget - llm_calls) if budget else 0

    graded, grade_calls = grade_plays(plays, args.backend, args.model,
                                      args.batch_size, max_calls=remaining)
    llm_calls += grade_calls

    intel = {
        "game": args.game,
        "events": len(rows),
        "plays": len(plays),
        "llm_calls": llm_calls,
        "call_budget": args.max_calls or None,
        "grades": {
            "mean": round(sum(g["grade"] or 0 for g in graded if g.get("grade")) /
                          max(1, sum(1 for g in graded if g.get("grade"))), 2) if any(g.get("grade") for g in graded) else None,
            "distribution": {str(k): sum(1 for g in graded if g.get("grade") == k) for k in range(1, 6)},
            "key_moments": sum(1 for g in graded if g.get("key_moment")),
        },
        "play_grades": graded,
        "goalie_features": goalie,
        "goalie_narrative": narrative,
    }

    if not args.skip_vision:
        audit_csv = args.out.with_name("visual_audit.csv")
        remaining = max(0, budget - llm_calls) if budget else 0
        intel["visual_audit"] = visual_audit(
            rows, args.plan, args.game, args.parts_dir, audit_csv,
            max_audit=args.max_audit, backend=args.backend,
            vision_model=args.vision_model, max_calls=remaining)
        llm_calls += intel["visual_audit"].get("llm_calls", 0)
        intel["llm_calls"] = llm_calls

    args.out.with_name("goalie_merged.json").write_text(json.dumps(goalie, indent=2))
    args.out.write_text(json.dumps(intel, indent=2))
    print(json.dumps({k: intel[k] for k in ("game", "events", "plays", "grades", "llm_calls")}, indent=2))
    if "visual_audit" in intel:
        print(json.dumps(intel["visual_audit"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
