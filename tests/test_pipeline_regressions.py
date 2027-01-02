"""Regression tests for CI ingestion, LLM adjudication, and stride-6 event fixes."""
from __future__ import annotations

import json
import sys
from pathlib import Path
from unittest.mock import patch

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "hockey_research"))

import adjudicate as ADJ  # noqa: E402
import claude_verify_events as CVE  # noqa: E402
import events as EV  # noqa: E402
import qc_replay_segments as QCR  # noqa: E402


def test_claude_verifier_uses_centered_rink_coordinates():
    prompt = CVE.SYSTEM_PROMPT
    assert "-89" in prompt and "+89" in prompt
    assert "-42.5" in prompt and "+42.5" in prompt
    assert "x=0 own goal" not in prompt


def test_extract_json_array_handles_brackets_in_prose():
    raw = 'Note [context]: [{"i": 0, "verdict": "keep", "confidence": 0.9}] trailing [ok]'
    out = CVE.extract_json_array(raw)
    assert len(out) == 1 and out[0]["verdict"] == "keep"


def test_call_backend_forwards_custom_system_prompt():
    custom = "CUSTOM SYSTEM PROMPT"
    with patch.object(CVE, "call_api", return_value="ok") as m_api:
        CVE.call_backend("hi", "api", "claude-haiku-4-5", system=custom)
        assert m_api.call_args.kwargs["system"] == custom

    with patch.object(CVE, "call_cli", return_value="ok") as m_cli:
        CVE.call_backend("hi", "cli", "claude-haiku-4-5", system=custom)
        assert m_cli.call_args.kwargs["system"] == custom

    with patch.object(CVE, "call_openai_compatible", return_value="ok") as m_gh:
        CVE.call_backend("hi", "github", "openai/gpt-4o-mini", system=custom)
        assert m_gh.call_args.kwargs["system"] == custom


def test_adjudicate_uses_system_prompt_and_rejects_unknown_events():
    ev = pd.DataFrame([{
        "frame": 60, "t": 1.0, "event": "PUCK_BATTLE", "subtype": "BOARD_BATTLE",
        "team": "HOME", "track_id": -1, "x_ft": 50.0, "y_ft": 20.0,
        "x_start_ft": 50.0, "y_start_ft": 20.0, "x_end_ft": 50.0, "y_end_ft": 20.0,
        "meta": "dur=0.70s,n=2",
    }])
    pl = pd.DataFrame([{
        "frame": 60, "t": 1.0, "track_id": 1, "role_cid": 4, "team": "HOME",
        "foot_x_ft": 51.0, "foot_y_ft": 20.0,
    }])
    pk = pd.DataFrame([
        {"frame": 60, "t": 1.0, "x_ft": 50.0, "y_ft": 20.0},
    ])
    fake = json.dumps([{
        "i": 0, "verdict": "reclassify", "event": "MADE_UP_EVENT",
        "subtype": "FOO", "team": "HOME", "confidence": 0.99, "note": "bad label",
    }])
    with patch.object(ADJ._load_cve(), "call_backend", return_value=fake) as m:
        out, rep = ADJ.adjudicate_events(ev, pl, pk, backend="github", model="openai/gpt-4o-mini")
        assert m.call_args.kwargs["system"] == ADJ.SYSTEM_PROMPT
    assert rep["n_reclassify"] == 0
    assert out.iloc[0]["event"] == "PUCK_BATTLE"


def test_find_missed_candidates_ignores_teleport_blue_line_jump():
    ev = pd.DataFrame([{
        "frame": 6, "t": 0.1, "event": "PASS_COMPLETE", "subtype": "",
        "team": "HOME", "track_id": 1, "x_ft": 0.0, "y_ft": 0.0, "meta": "",
    }])
    # Jump 60 ft in 0.1s (> 400 mph) across x=25 blue line
    pk = pd.DataFrame([
        {"frame": i * 6, "t": i * 0.1, "x_ft": -10.0 if i < 4 else 50.0, "y_ft": 0.0}
        for i in range(10)
    ])
    missed = ADJ.find_missed_candidates(ev, pk)
    assert not any(c["kind"] == "__missed_zone__" for c in missed)


def test_direct_video_url_detection():
    assert QCR._is_direct_video_url("https://ok.ru/videoembed/18170598394454")
    assert QCR._is_direct_video_url("https://cdn.example.com/game.mp4?token=1")
    assert not QCR._is_direct_video_url("https://share.google/y9MTiEiw6P0YHWzkG")


def test_source_file_mode_skips_video_pull_api(tmp_path):
    missing = tmp_path / "does_not_exist.mp4"
    out = tmp_path / "report.json"
    with patch.object(QCR.GV, "ensure_api", side_effect=AssertionError("should not start API")):
        with patch.object(sys, "argv", [
            "qc_replay_segments",
            "--source-file", str(missing),
            "--home", "MIN", "--away", "MTL",
            "--out", str(out),
        ]):
            rc = QCR.main()
    assert rc == 1
    assert json.loads(out.read_text())["status"] == "missing_source_file"


def test_shot_detected_at_stride_6_10fps():
    """60fps source sampled at QC_STRIDE=6 (frame_gap=6, dt=0.10s) must still detect shots."""
    # Shooter HOME #10 at (60, 0) fires a 68 mph (100 ft/s) wrist shot toward x=+89 net
    frames = [0, 6, 12, 18, 24, 30]
    pucks = pd.DataFrame([
        {"frame": 0, "t": 0.0, "x_ft": 59.0, "y_ft": 0.0, "score": 0.9, "observed": 1},
        {"frame": 6, "t": 0.1, "x_ft": 60.0, "y_ft": 0.0, "score": 0.9, "observed": 1},
        {"frame": 12, "t": 0.2, "x_ft": 70.0, "y_ft": 0.0, "score": 0.9, "observed": 1},
        {"frame": 18, "t": 0.3, "x_ft": 80.0, "y_ft": 0.0, "score": 0.9, "observed": 1},
        {"frame": 24, "t": 0.4, "x_ft": 88.5, "y_ft": 0.0, "score": 0.9, "observed": 1},
        {"frame": 30, "t": 0.5, "x_ft": 89.2, "y_ft": 0.0, "score": 0.9, "observed": 1},
    ])
    pl_rows = []
    for f in frames:
        t = f / 60.0
        # HOME attacker near puck
        pl_rows.append({
            "frame": f, "t": t, "track_id": 10, "role_cid": 4, "team": "HOME",
            "foot_x_ft": 59.5, "foot_y_ft": 0.5,
        })
        # AWAY goalie at x=+86 so attack_gx infers HOME attacks +89
        pl_rows.append({
            "frame": f, "t": t, "track_id": 99, "role_cid": 1, "team": "AWAY",
            "foot_x_ft": 86.0, "foot_y_ft": 0.0,
        })
    players = pd.DataFrame(pl_rows)
    ev = EV.detect_events(players, pucks)
    assert "SHOT_ATTEMPT" in set(ev["event"]), f"expected SHOT_ATTEMPT, got:\n{ev}"


def test_extract_json_array_ignores_think_block():
    raw = '<think>maybe [not json]</think>\n[{"i": 0, "verdict": "keep"}]'
    out = CVE.extract_json_array(raw)
    assert out == [{"i": 0, "verdict": "keep"}]


def test_ollama_verify_budget_covers_a_56_event_batch():
    captured = {}

    class Resp:
        def read(self):
            return json.dumps({"response": "[]", "done_reason": "stop"}).encode()

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    def fake_urlopen(req, timeout=0):
        captured["body"] = json.loads(req.data.decode())
        return Resp()

    with patch("urllib.request.urlopen", fake_urlopen):
        CVE.call_ollama("verify", "qwen3:1.7b")
    opts = captured["body"]["options"]
    # Measured 56-event verdict JSON is about 3200 tokens. 2048 truncated it.
    assert opts["num_predict"] >= 4096
    assert opts["num_ctx"] >= opts["num_predict"] + 2048


def test_truncated_ollama_output_is_not_parsed_as_a_verdict():
    class Resp:
        def read(self):
            return json.dumps({
                "response": '[{"i": 0, "verdict": "keep"',
                "done_reason": "length",
            }).encode()

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    with patch("urllib.request.urlopen", lambda req, timeout=0: Resp()):
        try:
            CVE.call_ollama("verify", "qwen3:1.7b")
        except RuntimeError as exc:
            assert "truncated" in str(exc)
        else:
            raise AssertionError("truncated ollama output was treated as complete")


def test_verify_batch_splits_when_one_response_cannot_hold_every_verdict():
    rows = [
        {"frame": str(i), "t": str(i), "event": "ZONE_ENTRY", "subtype": "", "team": "HOME",
         "track_id": "1", "x_ft": "0", "y_ft": "0", "x_start_ft": "", "y_start_ft": "",
         "x_end_ft": "", "y_end_ft": "", "meta": ""}
        for i in range(4)
    ]
    calls = {"n": 0}

    def fake_backend(prompt, backend, model, system=None):
        calls["n"] += 1
        n = prompt.count("ZONE_ENTRY")
        if n > 2:
            return "not json"
        return json.dumps([
            {"i": i, "verdict": "keep", "event": "ZONE_ENTRY", "subtype": "", "confidence": 0.5, "note": "ok"}
            for i in range(n)
        ])

    with patch.object(CVE, "call_backend", fake_backend):
        out = CVE.verify_batch(rows, "ollama", "qwen3:1.7b")
    assert [r["verifier_verdict"] for r in out] == ["keep"] * 4
    assert calls["n"] >= 3
