"""Broadcast scorebug reader: score changes are ground-truth GOALs that need no puck.

Goalmouth scrambles hide the puck at the moment it crosses the line, and replay
angles (behind the net) show it through the mesh where detectors miss it. The
scorebug still flips the scoring team's number. Read it, then:
  * confirm / re-team a detected GOAL near the change, or
  * add a GOAL at the moment the game clock froze (clock stops on the goal).
"""
from __future__ import annotations

import re

import cv2
import numpy as np

ALIASES = {
    "LAK": ("LA",), "TBL": ("TB",), "NJD": ("NJ",), "SJS": ("SJ",), "VGK": ("VEG", "VGS"),
    "WSH": ("WAS",), "MTL": ("MON",), "CBJ": ("CLB",), "NSH": ("NAS",), "WPG": ("WIN",),
    "UTA": ("UTAH", "UTH"),
}
CLOCK_RE = re.compile(r"^(\d{1,2})[:.](\d{2})$")
TENTHS_RE = re.compile(r"^(\d{1,2})\.(\d)$")
PERIOD_RE = re.compile(r"^(1ST|2ND|3RD|OT|\dOT|SO)$")


def _names(abbr: str) -> set[str]:
    a = abbr.upper()
    return {a, *ALIASES.get(a, ())}


def _ocr():
    from rapidocr_onnxruntime import RapidOCR

    return RapidOCR()


def _clock_secs(txt: str) -> float | None:
    t = txt.strip()
    m = CLOCK_RE.match(t)
    if m:
        return int(m.group(1)) * 60 + int(m.group(2))
    m = TENTHS_RE.match(t)
    return int(m.group(1)) + int(m.group(2)) / 10.0 if m else None


def _rect(box) -> tuple[float, float, float, float]:
    b = np.asarray(box, dtype=float)
    return b[:, 0].min(), b[:, 1].min(), b[:, 0].max(), b[:, 1].max()


def _rec(ocr, roi: np.ndarray, r, pad_x: float, pad_y: float, scale: float):
    """Recognition only on a padded rect -> (text, conf) or None."""
    xa, ya, xb, yb = r
    xa, xb = int(max(0, xa - pad_x)), int(min(roi.shape[1], xb + pad_x))
    ya, yb = int(max(0, ya - pad_y)), int(min(roi.shape[0], yb + pad_y))
    if yb - ya < 4 or xb - xa < 4:
        return None
    cell = cv2.resize(roi[ya:yb, xa:xb], None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    res, _ = ocr(cv2.copyMakeBorder(cell, 12, 12, 12, 12, cv2.BORDER_REPLICATE), use_det=False, use_cls=False)
    return (str(res[0][0]).strip(), float(res[0][1])) if res else None


SCORE_FIX = str.maketrans({"O": "0", "o": "0", "D": "0", "I": "1", "l": "1", "|": "1"})


def _team_in_tok(tok: str, names: set[str]) -> tuple[str, int, int] | None:
    """(name, start char, end char of its score) when a team abbrev appears in an OCR token.
    OCR merges bug rows ("NYI 2PIT 3", "NYIOF" = "NYI 0"), so search inside the token."""
    for n in sorted(names, key=len, reverse=True):
        for m in re.finditer(re.escape(n), tok):
            prev_ok = m.start() == 0 or not tok[m.start() - 1].isalpha() or tok[m.start() - 1] in "OoDIl"
            sc = re.match(r"\s*([0-9OoDIl|]{1,2})", tok[m.end():])
            if sc and prev_ok:
                return n, m.start(), m.end() + sc.end()
            if tok == n:
                return n, 0, len(n)
    return None


def _team_tok(t: str, names: set[str]) -> str | None:
    hit = _team_in_tok(t, names)
    return hit[0] if hit else None


def _score_cell(box, tok: str, hit: tuple[str, int, int]) -> tuple[float, float, float, float]:
    """Score cell for a team abbrev: right of the box, or split out of a merged token."""
    x1, y1, x2, y2 = _rect(box)
    h = max(6.0, y2 - y1)
    name, a, b = hit
    if b == a + len(name) and len(tok) == len(name):
        return x2, y1, x2 + 1.6 * h, y2
    cw = (x2 - x1) / max(1, len(tok))
    xs = x1 + cw * (a + len(name))
    return xs, y1, max(x1 + cw * b, xs + 0.5 * h) + 0.15 * h, y2


def _read_score(ocr, roi: np.ndarray, r) -> tuple[int, float] | None:
    h = max(6.0, r[3] - r[1])
    got = _rec(ocr, roi, r, 0.0, 0.35 * h, 4.0)
    if not got:
        return None
    txt = got[0].replace(" ", "").translate(SCORE_FIX)
    if not txt.isdigit() or len(txt) > 2:
        return None
    return int(txt), got[1]


def locate(ocr, fr: np.ndarray, home: str, away: str) -> list[dict]:
    """Candidate bug locations, best-first — one per screen band (top, then
    bottom). Broadcasts can carry two bugs (scorebug top, ticker bottom) and
    celebration overlays occlude only one of them, so returning a single loc
    loses the score exactly when it flips. Per band the priority is: team
    abbrevs (score cell right of the name), then the shots-row logo bug
    (digit cell left of each SHOTS label, away first), then the generic
    two-largest-digits logo bug."""
    H = fr.shape[0]
    hn, an = _names(home), _names(away)
    cands: list[dict] = []
    for y0, y1 in ((0, int(0.25 * H)), (int(0.78 * H), H)):
        res, _ = ocr(fr[y0:y1])
        if not res:
            continue
        toks = [(box, str(txt).strip().upper(), float(cf)) for box, txt, cf in res]
        base: dict = {"y0": y0, "y1": y1}
        hb = next(((b, t, _team_in_tok(t, hn)) for b, t, _ in toks if _team_in_tok(t, hn)), None)
        ab = next(((b, t, _team_in_tok(t, an)) for b, t, _ in toks if _team_in_tok(t, an)), None)
        ck = next((b for b, t, c in toks if c >= 0.80 and _clock_secs(t) is not None), None)
        if ck is not None:
            base["clock"] = _rect(ck)
        band: list[dict] = []
        if hb is not None and ab is not None:
            loc = dict(base)
            loc.update(home=_score_cell(*hb), away=_score_cell(*ab),
                       anchor=_rect(hb[0]), anchor_ok=hn)
            band.append(loc)
        per = next((b for b, t, _ in toks if PERIOD_RE.match(t)), None)
        shot_rows = [_rect(b) for b, t, _ in toks if any(k in t.replace(" ", "") for k in ("SHOT", "SOG", "GOAL", "OTS"))]
        # Shots-row bug (e.g. UTA@NSH): no abbrevs, logos flank "SHOTS <n>"
        # counters; the score is the digit cell just left of each SHOTS label,
        # away listed first. The shot counts themselves sit ON the shot row and
        # must not be mistaken for scores.
        rows = sorted(set(shot_rows), key=lambda r: r[0])
        if per is not None and len(rows) == 2:
            (ax0, ay0, ax1, ay1), (hx0, hy0, hx1, hy1) = rows
            hh = max(ay1 - ay0, hy1 - hy0, 8.0)
            def _left_cell(sx0, sy0, sy1):
                return (sx0 - 3.4 * hh, sy0 - 0.4 * hh, sx0 - 0.15 * hh, sy1 + 1.1 * hh)
            ca, ch = _left_cell(ax0, ay0, ay1), _left_cell(hx0, hy0, hy1)
            if _read_score(ocr, fr[y0:y1], ca) and _read_score(ocr, fr[y0:y1], ch):
                loc = dict(base)
                loc.update(away=ca, home=ch, anchor=_rect(per), anchor_ok=None)
                band.append(loc)
        on_shot_row = lambda r: any(abs(0.5 * (r[1] + r[3]) - 0.5 * (q[1] + q[3])) < 0.6 * (q[3] - q[1]) for q in shot_rows)  # noqa: E731
        digs = [(_rect(b), t) for b, t, c in toks if t.isdigit() and len(t) <= 2 and c >= 0.8 and not on_shot_row(_rect(b))]
        if per is not None and len(digs) >= 2:
            hmax = max(r[3] - r[1] for r, _ in digs)
            big = [r for r, _ in digs if (r[3] - r[1]) >= 0.80 * hmax]
            if len(big) == 2:
                r1, r2 = big
                hh = 0.5 * ((r1[3] - r1[1]) + (r2[3] - r2[1]))
                same_row = abs(0.5 * (r1[1] + r1[3]) - 0.5 * (r2[1] + r2[3])) < 0.5 * hh
                first, second = sorted(big, key=(lambda r: r[0]) if same_row else (lambda r: r[1]))
                widen = lambda r: (0.5 * (r[0] + r[2]) - 0.8 * hh, r[1], 0.5 * (r[0] + r[2]) + 0.8 * hh, r[3])  # noqa: E731
                loc = dict(base)
                loc.update(away=widen(first), home=widen(second), anchor=_rect(per), anchor_ok=None)
                band.append(loc)
        cands.extend(band)
    return cands


def read_frame(ocr, fr: np.ndarray, loc: dict) -> dict:
    roi = fr[loc["y0"]:loc["y1"]]
    a = _rec(ocr, roi, loc["anchor"], 3, 3, 2.0)
    ok = bool(a) and (bool(_team_tok(a[0].upper(), loc["anchor_ok"])) if loc["anchor_ok"]
                      else bool(PERIOD_RE.match(a[0].upper())))
    if not ok:
        return {"home": None, "away": None, "clock": None}
    ck = _rec(ocr, roi, loc["clock"], 4, 3, 2.0) if "clock" in loc else None
    return {
        "home": _read_score(ocr, roi, loc["home"]),
        "away": _read_score(ocr, roi, loc["away"]),
        "clock": _clock_secs(ck[0]) if ck and ck[1] >= 0.80 else None,
    }


def _accept(v: tuple[int, float] | None) -> int | None:
    """Thin/round glyphs ("0") score low in recognition even when right; min_hold guards noise."""
    if not v:
        return None
    return v[0] if v[1] >= 0.5 or (v[0] == 0 and v[1] >= 0.2) else None


def read_series(video: str, start: int, end: int, home: str, away: str, every_s: float = 0.5,
                relocate_s: float = 2.0) -> list[dict]:
    cap = cv2.VideoCapture(str(video))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    step = max(1, int(round(every_s * fps)))
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(start))
    ocr = _ocr()
    rows = []
    locs: list[dict] = []
    last_locate_t = -1e9
    f = int(start)
    while f < int(end):
        if (f - start) % step == 0:
            ok, fr = cap.read()
            if not ok:
                break
            t = f / fps
            r = None
            hit = -1
            for i, loc in enumerate(locs):
                r = read_frame(ocr, fr, loc)
                if r and (r["home"] or r["away"]):
                    hit = i
                    break
            if hit > 0:
                locs.insert(0, locs.pop(hit))  # promote the readable bug
            if not (r and (r["home"] or r["away"])) and t - last_locate_t >= relocate_s:
                last_locate_t = t
                new = locate(ocr, fr, home, away)
                if new:
                    locs = new
                    for loc in locs:
                        r = read_frame(ocr, fr, loc)
                        if r and (r["home"] or r["away"]):
                            break
            if r and (r["home"] or r["away"]):
                rows.append({
                    "frame": f, "t": f / fps,
                    "home": _accept(r.get("home")),
                    "away": _accept(r.get("away")),
                    "clock": r.get("clock"),
                })
        elif not cap.grab():
            break
        f += 1
    cap.release()
    return rows


def _clock_running(rows: list[dict], t: float, span_s: float = 3.0) -> bool | None:
    """Did the clock run continuously across t? In live play clock + video time is constant.
    A goal breaks it: the clock freezes, or the edit jumps to the next faceoff. None if unread."""
    pts = [(r["t"], r["clock"]) for r in rows if abs(r["t"] - t) <= span_s and r.get("clock") is not None]
    if len(pts) < 3 or not any(pt < t for pt, _ in pts) or not any(pt >= t for pt, _ in pts):
        return None
    cs = [c for _, c in pts]
    if max(cs) - min(cs) < 2:
        return False
    k = [c + pt for pt, c in pts]
    return max(k) - min(k) <= 2.0


def score_changes(rows: list[dict], min_hold: int = 2) -> list[dict]:
    """Stable +1 steps per side. A step while the clock runs continuously is noise (e.g. the
    SOG row); a broken clock (frozen or edited) lets a single prior read serve as baseline."""
    out = []
    for side in ("home", "away"):
        stable, run_v, run_n, run_first = None, None, 0, None
        last_stable_t, weak = None, None  # weak = (value, t) seen once before any stable value
        for r in rows:
            v = r.get(side)
            if v is None:
                continue
            if v == run_v:
                run_n += 1
            else:
                if stable is None and run_v is not None and run_n == 1:
                    weak = (run_v, run_first["t"])
                run_v, run_n, run_first = v, 1, r
            if run_n < min_hold:
                if v == stable:
                    last_stable_t = r["t"]
                continue
            base = stable
            if base is None and weak is not None and v == weak[0] + 1:
                base, last_stable_t = weak[0], weak[1]
            if base is None:
                stable = v
            elif v == base + 1:
                running = _clock_running(rows, run_first["t"])
                if running is True or (stable is None and running is not False):
                    if stable is None or run_n >= 6:
                        stable = v  # persistent new value: rebase without claiming a goal
                    continue
                out.append({"team": "HOME" if side == "home" else "AWAY", "t_change": run_first["t"],
                            "t_prev": last_stable_t, "score": v})
                stable = v
            elif v != base:
                continue  # misread or reset: never move the baseline backwards on noise
            last_stable_t = r["t"]
    return sorted(out, key=lambda c: c["t_change"])


def goal_time(rows: list[dict], ch: dict) -> tuple[float, bool]:
    """Clock freezes on the goal: first read of the frozen value before the change."""
    pre = [r for r in rows if r["t"] < ch["t_change"] and r.get("clock") is not None]
    if pre:
        frozen = pre[-1]["clock"]
        first, ticking = pre[-1]["t"], None
        for r in reversed(pre):
            if r["clock"] != frozen:
                ticking = r["t"]
                break
            first = r["t"]
        return (0.5 * (first + ticking) if ticking is not None and first - ticking <= 1.5 else first), True
    return (ch["t_prev"] if ch.get("t_prev") is not None else ch["t_change"]), False


def reconcile_goals(events, changes: list[dict], rows: list[dict], fps: float, window_s: float = 6.0,
                    lag_s: float = 30.0):
    """Score changes own GOAL truth: keep/re-team a nearby detected GOAL, else add one."""
    import pandas as pd

    ev = events.copy() if events is not None and len(events) else pd.DataFrame(
        columns=["frame", "t", "event", "subtype", "team", "track_id", "x_ft", "y_ft",
                 "x_start_ft", "y_start_ft", "x_end_ft", "y_end_ft", "meta"])
    added = []
    nan = float("nan")
    claimed: list[tuple[float, float | None]] = []  # (goal t, frozen clock)
    for ch in changes:
        tg, clocked = goal_time(rows, ch)
        frozen = next((r["clock"] for r in reversed(rows) if r["t"] < ch["t_change"] and r.get("clock") is not None), None)
        claimed.append((tg, frozen if clocked else None))
        lo, hi = (tg - window_s if clocked else ch["t_change"] - lag_s), ch["t_change"] + 0.5
        g = ev[(ev["event"] == "GOAL") & (ev["t"] >= lo) & (ev["t"] <= hi)] if len(ev) else ev
        if len(g):
            i = (g["t"] - tg).abs().idxmin()
            claimed[-1] = (float(ev.at[i, "t"]), claimed[-1][1])
            if ev.at[i, "team"] != ch["team"]:
                ev.at[i, "team"] = ch["team"]
                ev.at[i, "meta"] = f"{ev.at[i, 'meta']},scorebug_reteam"
            continue
        added.append({
            "frame": int(round((tg - 0.3) * fps)), "t": round(tg - 0.3, 3), "event": "SHOT_ATTEMPT", "subtype": "SOG",
            "team": ch["team"], "track_id": -1, "x_ft": nan, "y_ft": nan,
            "x_start_ft": nan, "y_start_ft": nan, "x_end_ft": nan, "y_end_ft": nan,
            "meta": "outcome=SOG,synth=scorebug_shot",
        })
        added.append({
            "frame": int(round(tg * fps)), "t": round(tg, 3), "event": "GOAL", "subtype": "",
            "team": ch["team"], "track_id": -1, "x_ft": nan, "y_ft": nan,
            "x_start_ft": nan, "y_start_ft": nan, "x_end_ft": nan, "y_end_ft": nan,
            "meta": f"synth=scorebug,score={ch['score']},t_change={ch['t_change']:.1f}",
        })
    # Unclaimed GOALs with the bug readable well after them never moved the score; a later
    # GOAL in the same stoppage (clock never ran again) is a replay of a claimed goal.
    dropped = []
    claimed_t = {round(tc, 3) for tc, _ in claimed}
    if len(ev):
        for i in ev.index[ev["event"] == "GOAL"]:
            t, tm = float(ev.at[i, "t"]), str(ev.at[i, "team"])
            if round(t, 3) in claimed_t or "synth=scorebug" in str(ev.at[i, "meta"]):
                continue
            side = "home" if tm == "HOME" else "away"
            later = [r for r in rows if t + lag_s <= r["t"] <= t + lag_s + 30.0 and r.get(side) is not None]
            if len(later) >= 3:
                dropped.append(i)  # a real goal's score change would have claimed it within lag_s
    if len(ev) and claimed:
        for i in ev.index[ev["event"] == "GOAL"]:
            t = float(ev.at[i, "t"])
            for tc, frozen in claimed:
                if frozen is None or t <= tc + 1.0:
                    continue
                between = [r["clock"] for r in rows if tc < r["t"] <= t and r.get("clock") is not None]
                after = [r["clock"] for r in rows if r["t"] > tc and r.get("clock") is not None]
                if all(c == frozen for c in between) and frozen in after and i not in dropped:
                    dropped.append(i)
                    break
    if dropped:
        ev = ev.drop(index=dropped)
    if added:
        ev = pd.concat([ev, pd.DataFrame(added)], ignore_index=True) if len(ev) else pd.DataFrame(added)
    if added or dropped:
        ev = ev.sort_values(["t", "frame"]).reset_index(drop=True)
    return ev, added
