"""The game-video path speaks the video-pull /download contract."""
from __future__ import annotations

import sys
from pathlib import Path
from urllib.parse import parse_qs, urlencode

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import hockey_research.game_videos as GV  # noqa: E402


def test_clip_query_matches_the_api_example():
    params = GV.download_query(
        "https://share.google/y9MTiEiw6P0YHWzkG",
        index=20,
        quality="480",
        start=300,
        end=360,
    )
    qs = parse_qs(urlencode(params))
    assert qs["url"] == ["https://share.google/y9MTiEiw6P0YHWzkG"]
    assert qs["index"] == ["20"]
    assert qs["quality"] == ["480"]
    assert qs["start"] == ["300"]
    assert qs["end"] == ["360"]
    assert "page" not in qs


def test_full_game_query_omits_the_window():
    params = GV.download_query(
        "https://share.google/y9MTiEiw6P0YHWzkG",
        index=20,
        quality="480",
    )
    assert "start" not in params
    assert "end" not in params


def test_later_page_is_passed_through():
    params = GV.download_query("https://share.google/y9MTiEiw6P0YHWzkG", index=3, page=2)
    assert params["page"] == "2"
    assert params["index"] == "3"


def test_title_gives_home_and_away():
    title = "Tampa Bay Lightning @ Pittsburgh Penguins - NHL Regular Season - Full Game Replay"
    assert GV.teams_from_title(title) == ("PIT", "TBL")
    assert GV.teams_from_title("Washington Capitals @ Dallas Stars - NHL") == ("DAL", "WSH")
    assert GV.teams_from_title("no separator") == ("HOME", "AWAY")


def test_job_key_roundtrip():
    assert GV.job_key(1, 20) == "p1i20"
    assert GV.parse_job_key("p1i20") == (1, 20)
