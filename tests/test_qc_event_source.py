"""QC must score the pipeline's segment-aware events, not a global rebuild."""
from __future__ import annotations

import os
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("HOCKEY_ROOT", str(ROOT))
sys.path.insert(0, str(ROOT / "hockey_research"))
import qc_few_clips as Q  # noqa: E402


def _ev(team: str) -> pd.DataFrame:
    return pd.DataFrame([
        {"frame": 684, "t": 11.411, "event": "SHOT_ATTEMPT", "team": team},
        {"frame": 716, "t": 11.945, "event": "GOAL", "team": team},
    ])


def test_pipeline_events_win_at_equal_length(tmp_path):
    p = tmp_path / "events.csv"
    _ev("AWAY").to_csv(p, index=False)
    ev = Q.choose_events(p, lambda: _ev("HOME"))
    assert ev.loc[ev["event"] == "GOAL", "team"].tolist() == ["AWAY"]


def test_rebuild_when_pipeline_missing_or_empty(tmp_path):
    p = tmp_path / "events.csv"
    assert Q.choose_events(p, lambda: _ev("HOME"))["team"].iloc[-1] == "HOME"
    pd.DataFrame(columns=["frame", "t", "event", "team"]).to_csv(p, index=False)
    assert Q.choose_events(p, lambda: _ev("HOME"))["team"].iloc[-1] == "HOME"
