"""Calibrated mid-gap blade association for Continuous Puck Belief.

Learned logistic over geometric features (no RGB required for v1).
Positive = blade near the held-out truth path through a dark gap.
Used to score MHT coast vs pass hypotheses and soft dark observations.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

WEIGHTS_PATH = Path(__file__).resolve().parent / "puck_assoc_weights.json"

# Feature order (stable for train/infer)
FEATURE_NAMES = (
    "bsc",
    "d_lock",
    "d_coast",
    "along_n",
    "cross_n",
    "leave_n",
    "anti_coast",
    "dark_s",
    "lock_spd_n",
    "orphan",
)


@dataclass
class AssocWeights:
    w: np.ndarray
    b: float
    feature_names: tuple[str, ...] = FEATURE_NAMES

    def logit(self, x: np.ndarray) -> float:
        return float(self.b + np.dot(self.w, x))

    def prob(self, x: np.ndarray) -> float:
        z = self.logit(x)
        if z >= 0:
            return float(1.0 / (1.0 + math.exp(-z)))
        ez = math.exp(z)
        return float(ez / (1.0 + ez))


def _default_weights() -> AssocWeights:
    """Hand prior until trained: prefer strong blades leaving lock with coast-agree or clear leave."""
    # bsc, d_lock, d_coast, along_n, cross_n, leave_n, anti_coast, dark_s, lock_spd_n, orphan
    w = np.array([2.2, -0.04, -0.06, 0.8, -0.5, 0.9, -0.8, -0.4, 0.3, 0.35], dtype=float)
    return AssocWeights(w=w, b=-1.2)


def load_weights(path: Path | None = None) -> AssocWeights:
    p = Path(path) if path is not None else WEIGHTS_PATH
    if not p.exists():
        return _default_weights()
    raw = json.loads(p.read_text())
    names = tuple(raw.get("feature_names", FEATURE_NAMES))
    w = np.asarray(raw["w"], dtype=float)
    if len(w) != len(FEATURE_NAMES):
        return _default_weights()
    return AssocWeights(w=w, b=float(raw["b"]), feature_names=names)


def load_mht_params(path: Path | None = None) -> dict:
    """Optional tuned MHT knobs stored next to assoc weights."""
    defaults = {
        "mht_assoc_margin": 0.75,
        "mht_commit_frames": 4,
        "mht_dark_obs_p": 0.72,
        "mht_min_leave_ft": 16.0,
    }
    p = Path(path) if path is not None else WEIGHTS_PATH
    if not p.exists():
        return defaults
    raw = json.loads(p.read_text())
    out = dict(defaults)
    for k in defaults:
        if k in raw:
            out[k] = type(defaults[k])(raw[k])
    return out


def save_weights(aw: AssocWeights, path: Path | None = None) -> Path:
    p = Path(path) if path is not None else WEIGHTS_PATH
    p.write_text(
        json.dumps(
            {
                "feature_names": list(aw.feature_names),
                "w": [float(x) for x in aw.w],
                "b": float(aw.b),
            },
            indent=2,
        )
    )
    return p


_WEIGHTS: AssocWeights | None = None


def get_weights() -> AssocWeights:
    global _WEIGHTS
    if _WEIGHTS is None:
        _WEIGHTS = load_weights()
    return _WEIGHTS


def set_weights(aw: AssocWeights) -> None:
    global _WEIGHTS
    _WEIGHTS = aw


def blade_features(
    *,
    bx: float,
    by: float,
    bsc: float,
    tid: int,
    lx: float,
    ly: float,
    cvx: float,
    cvy: float,
    dark_s: float,
) -> np.ndarray:
    """Geometric association features for one blade vs lock-coast ray."""
    csp = math.hypot(cvx, cvy)
    dx, dy = bx - lx, by - ly
    d_lock = math.hypot(dx, dy)
    if csp > 1e-3:
        along = (dx * cvx + dy * cvy) / csp
        cross = abs(dx * cvy - dy * cvx) / csp
        coast_x = lx + cvx * max(dark_s, 0.05)
        coast_y = ly + cvy * max(dark_s, 0.05)
        d_coast = math.hypot(bx - coast_x, by - coast_y)
        anti = 1.0 if along < -2.0 else 0.0
    else:
        along, cross, d_coast, anti = 0.0, d_lock, d_lock, 0.0
    leave = max(0.0, d_lock - 8.0)
    return np.array(
        [
            float(np.clip(bsc, 0.0, 1.0)),
            float(np.clip(d_lock / 60.0, 0.0, 2.0)),
            float(np.clip(d_coast / 40.0, 0.0, 2.0)),
            float(np.clip(along / 40.0, -1.5, 2.0)),
            float(np.clip(cross / 20.0, 0.0, 2.0)),
            float(np.clip(leave / 40.0, 0.0, 2.0)),
            float(anti),
            float(np.clip(dark_s / 1.5, 0.0, 2.0)),
            float(np.clip(csp / 80.0, 0.0, 2.0)),
            1.0 if tid < 0 else 0.0,
        ],
        dtype=float,
    )


def score_blade(
    *,
    bx: float,
    by: float,
    bsc: float,
    tid: int,
    lx: float,
    ly: float,
    cvx: float,
    cvy: float,
    dark_s: float,
    weights: AssocWeights | None = None,
) -> float:
    aw = weights or get_weights()
    x = blade_features(
        bx=bx, by=by, bsc=bsc, tid=tid, lx=lx, ly=ly, cvx=cvx, cvy=cvy, dark_s=dark_s,
    )
    return aw.prob(x)


def best_blade_assoc(
    blades: list[tuple],
    *,
    lx: float,
    ly: float,
    cvx: float,
    cvy: float,
    dark_s: float,
    near: list[tuple] | None = None,
    weights: AssocWeights | None = None,
) -> tuple[float, float, float, float, int] | None:
    """Return (bx, by, bsc, assoc_prob, tid) for best mid-gap blade, or None."""
    if not blades:
        return None
    # Optional tid from near skaters
    pairs: list[tuple[float, float, float, int]] = []
    for b in blades:
        bx, by, bsc = float(b[0]), float(b[1]), float(b[2])
        tid = -1
        if near:
            od = 1e9
            for t in near:
                d = math.hypot(bx - float(t[3]), by - float(t[4]))
                if d < od and d <= 9.0:
                    od, tid = d, int(t[0])
        pairs.append((bx, by, bsc, tid))

    best = None
    best_p = -1.0
    for bx, by, bsc, tid in pairs:
        p = score_blade(
            bx=bx, by=by, bsc=bsc, tid=tid,
            lx=lx, ly=ly, cvx=cvx, cvy=cvy, dark_s=dark_s, weights=weights,
        )
        if p > best_p:
            best_p = p
            best = (bx, by, bsc, p, tid)
    return best


def hypothesis_loglik(
    x: float,
    y: float,
    blades: list[tuple],
    *,
    lx: float,
    ly: float,
    cvx: float,
    cvy: float,
    dark_s: float,
    near: list[tuple] | None = None,
    weights: AssocWeights | None = None,
) -> float:
    """Log evidence that a hypothesis state is near a true puck/blade.

    Uses max blade assoc within reach of the hypothesis position, plus a
    weak coast-distance term so pure coast still has non-zero evidence.
    """
    hit = best_blade_assoc(
        blades, lx=lx, ly=ly, cvx=cvx, cvy=cvy, dark_s=dark_s, near=near, weights=weights,
    )
    if hit is None:
        # No sticks: prefer staying near ballistic coast
        csp = math.hypot(cvx, cvy)
        cx = lx + cvx * dark_s
        cy = ly + cvy * dark_s
        d = math.hypot(x - cx, y - cy)
        return -0.15 * d - 2.0

    bx, by, _bsc, p, _tid = hit
    d_h = math.hypot(x - bx, y - by)
    # High assoc + close to hyp → strong; far hyp from best blade → weak
    p = float(np.clip(p, 1e-4, 1.0 - 1e-4))
    return math.log(p) - 0.08 * d_h


def fit_logistic(
    X: np.ndarray,
    y: np.ndarray,
    *,
    l2: float = 0.5,
    lr: float = 0.15,
    steps: int = 800,
) -> AssocWeights:
    """L2-regularized class-balanced logistic regression (numpy)."""
    n, d = X.shape
    w = np.zeros(d, dtype=float)
    b = 0.0
    y = y.astype(float)
    n_pos = float(max(y.sum(), 1.0))
    n_neg = float(max(n - y.sum(), 1.0))
    # Balanced sample weights
    sw = np.where(y > 0.5, 0.5 * n / n_pos, 0.5 * n / n_neg).astype(float)
    sw_sum = float(sw.sum())
    for _ in range(steps):
        z = X @ w + b
        p = np.where(z >= 0, 1.0 / (1.0 + np.exp(-z)), np.exp(z) / (1.0 + np.exp(z)))
        err = (p - y) * sw
        gw = (X.T @ err) / sw_sum + l2 * w
        gb = float(err.sum() / sw_sum)
        w -= lr * gw
        b -= lr * gb
    return AssocWeights(w=w, b=float(b))
