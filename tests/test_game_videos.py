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
    assert GV.parse_job_key("p1i6s03") == (1, 6)


def test_full_game_windows_cover_the_timeline_and_combine():
    windows = GV.segment_windows(8311, 600)
    assert windows[0] == (0, 600)
    assert windows[-1] == (7800, 8311)
    assert all(b == nxt for (_, b), (nxt, _) in zip(windows, windows[1:]))
    assert GV.should_combine(len(windows))


def test_one_short_video_stays_one_file():
    assert GV.segment_windows(360, 600) == [(0, 360)]
    assert not GV.should_combine(1)


def test_a_full_period_window_is_split_into_finished_clips():
    """A period is longer than one model job. 300-900 finished; a later retry was cancelled."""
    windows = GV.clip_windows(420.0, 2460.4, 600)
    assert windows[0] == (420, 1020)
    assert windows[-1][1] == 2461
    assert all(b - a <= 600 for a, b in windows)
    assert all(b == nxt for (_, b), (nxt, _) in zip(windows, windows[1:]))
    assert GV.should_combine(len(windows))


def test_segment_length_grows_so_the_slate_fits():
    durations = [8311] * 14
    seg = GV.choose_segment_seconds(durations, cap=256, target=60)
    assert seg > 60
    assert sum(__import__("math").ceil(d / seg) for d in durations) <= 256


def test_full_game_detects_every_fourth_frame_one_at_a_time():
    from hockey_research.overlay_goals import render_command
    cmd = render_command(
        video=Path("v.mp4"), nframes=100, home="PIT", away="TBL",
        cache=Path("c"), out=Path("o.mp4"), stride=4, batch_size=1,
    )
    assert cmd[cmd.index("--stride") + 1] == "4"
    assert cmd[cmd.index("--batch-size") + 1] == "1"


def test_period_render_uses_the_qc_puck_size():
    import inspect
    src = inspect.getsource(GV.render_job)
    assert "--puck-imgsz" in src and "960" in src


def test_clip_frames_keep_grays_and_redecode_color():
    import cv2
    import numpy as np
    from hockey_research.render_nhl_broadcast import _ClipFrames

    path = Path("/tmp/nhl_clip_frames_test.mp4")
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 10, (32, 16))
    for i in range(8):
        writer.write(np.full((16, 32, 3), i * 20, np.uint8))
    writer.release()
    clip = _ClipFrames(str(path), 0, 8, 2, 32, 16)
    assert len(clip.grays) == len(clip.hists) >= 3
    assert clip.grays[0].shape == (16, 32)
    ks = [k for k, _f, _fr in clip.color_frames()]
    assert ks == list(range(len(clip.grays)))


def test_share_listing_is_not_sent_through_the_video_extractor(monkeypatch):
    import video_pull.app as vp

    probed: list[str] = []

    def fake_probe(url, retries=2):
        probed.append(url)
        return None

    monkeypatch.setattr(vp, "probe_video", fake_probe)
    monkeypatch.setattr(
        vp,
        "listing_links",
        lambda url, page=1: (
            "https://hockeyreplays.com/",
            "NHL Full Game Replays",
            [{"url": "https://hockeyreplays.com/rangers-stars", "title": "New York Rangers @ Dallas Stars"}],
            {},
        ),
    )
    monkeypatch.setattr(
        vp,
        "find_video_source",
        lambda page_url: ("https://ok.ru/videoembed/1", {"duration": 7133, "title": "."}),
    )
    page_url, source, info = vp.resolve_target("https://share.google/y9MTiEiw6P0YHWzkG", index=0)
    assert probed == []
    assert page_url.endswith("/rangers-stars")
    assert source == "https://ok.ru/videoembed/1"
    assert info["duration"] == 7133
    assert vp.is_listing_url("https://hockeyreplays.com/")
    assert not vp.is_listing_url(
        "https://hockeyreplays.com/new-york-rangers-dallas-stars-nhl-regular-season-full-game-replay-december-31-2026"
    )
    assert not vp.is_listing_url("https://ok.ru/videoembed/17537033308844")


def test_game_page_is_still_probed_before_sidebar_links(monkeypatch):
    import video_pull.app as vp

    page = "https://hockeyreplays.com/new-york-rangers-dallas-stars-nhl-regular-season-full-game-replay-december-31-2026"
    probed: list[str] = []

    def fake_probe(url, retries=2):
        probed.append(url)
        return {"duration": 7133, "title": "."}

    monkeypatch.setattr(vp, "probe_video", fake_probe)
    page_url, source, info = vp.resolve_target(page, index=0)
    assert probed == [page]
    assert page_url == page
    assert source == page
    assert info["duration"] == 7133


def test_curl_cffi_stays_inside_the_yt_dlp_impersonate_range():
    text = (ROOT / "video_pull" / "requirements.txt").read_text()
    assert "curl_cffi>=0.11,<0.18" in text


def test_game_videos_combine_fails_when_the_overlay_is_missing():
    text = (ROOT / ".github" / "workflows" / "game-videos.yml").read_text()
    assert "continue-on-error: true\n        run: python -m hockey_research.game_videos --combine" not in text
    assert "if-no-files-found: error" in text
    assert "--batch-size 20" in text
    assert "combine did not produce a finished overlay for every game" in text
    assert "cp /tmp/video_pull_api.log video_pull_api.log" in text


def test_unavailable_chrome_impersonate_is_not_requested(monkeypatch):
    import video_pull.app as vp

    monkeypatch.setattr(vp, "_IMPERSONATE_READY", False)
    opts = vp.ydl_opts()
    assert "impersonate" not in opts


def test_download_error_keeps_the_api_detail(tmp_path):
    import json
    import threading
    from http.server import BaseHTTPRequestHandler, HTTPServer

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            body = json.dumps({"detail": "ffmpeg clip failed: HTTP 403"}).encode()
            self.send_response(500)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, fmt, *args):
            return

    server = HTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    old = GV.api_base
    GV.api_base = lambda: f"http://127.0.0.1:{server.server_address[1]}"
    try:
        try:
            GV._download({"url": "https://ok.ru/videoembed/1"}, tmp_path / "clip.mp4", retries=1)
        except SystemExit as exc:
            assert "ffmpeg clip failed" in str(exc)
            assert "HTTP 403" in str(exc)
        else:
            raise AssertionError("failed download was treated as success")
    finally:
        GV.api_base = old
        server.shutdown()


def test_probe_error_keeps_the_api_detail():
    import json
    import threading
    from http.server import BaseHTTPRequestHandler, HTTPServer

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            body = json.dumps({"detail": "Upstream video extract failed for https://ok.ru/videoembed/1: blocked"}).encode()
            self.send_response(502)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, fmt, *args):
            return

    server = HTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        url = f"http://127.0.0.1:{server.server_address[1]}/probe"
        try:
            GV._get_json(url, retries=1, timeout=5)
        except Exception as exc:
            assert "Upstream video extract failed" in str(exc)
            assert "ok.ru/videoembed/1" in str(exc)
        else:
            raise AssertionError("502 probe was treated as success")
    finally:
        server.shutdown()


def test_timeline_joins_part_clips_and_leaves_a_full_game_alone():
    from video_pull.app import timeline_pieces
    assert timeline_pieces([2400, 2400], 2300, 2600) == [(0, 2300.0, 2400.0), (1, 0.0, 200.0)]
    assert timeline_pieces([8311], 0, 600) == [(0, 0.0, 600.0)]
