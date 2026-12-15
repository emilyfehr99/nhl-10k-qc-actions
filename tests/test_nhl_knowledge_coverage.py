"""Every event classification + analytics metric must attach game scenarios."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "hockey_research"))

import nhl_game_scenarios as GS  # noqa: E402
import nhl_knowledge as K  # noqa: E402


def test_all_events_and_metrics_have_scenarios():
    m = K.knowledge_manifest()
    cov = m["classification_coverage"]
    assert cov["events_missing_scenarios"] == []
    assert cov["metrics_missing_scenarios"] == []
    assert cov["events_with_scenarios"] == cov["events_total"] == 21
    assert cov["metrics_with_scenarios"] == cov["metrics_total"] >= 19


def test_scenario_docs_resolve():
    m = K.knowledge_manifest()
    have = {s["id"] for s in GS.GAME_SCENARIOS}
    for name, meta in m["events"].items():
        assert meta["scenario_docs"], name
        for d in meta["scenario_docs"]:
            assert d["id"] in have, f"{name} → {d['id']}"
            assert "address" in d and d["address"]
    for name, meta in m["metrics"].items():
        for d in meta["scenario_docs"]:
            assert d["id"] in have, f"metric {name} → {d['id']}"


def test_game_scenario_catalog_nonempty():
    assert GS.scenario_manifest()["n_scenarios"] >= 60
