#!/usr/bin/env python3
"""Claude verification layer for detected hockey events.

Reads an events.csv produced by the CV pipeline, batches events with their
local sequence context, asks Claude to verify/refine each detection, and
writes events_verified.csv plus verify_report.json.

Backends:
  api       - Anthropic Messages API (needs ANTHROPIC_API_KEY)
  cli       - `claude -p` subprocess (uses Claude Code login; needs `claude auth login`)
  ollama    - local Ollama server at localhost:11434 (free, no key; --model = ollama tag)
  github    - GitHub Models inference API (free; needs GITHUB_TOKEN/GH_TOKEN with models:read)
  gemini    - Google AI Studio OpenAI-compatible API (free key; needs GEMINI_API_KEY)
  openrouter- OpenRouter free/paid models (needs OPENROUTER_API_KEY)

Usage:
  python -m hockey_research.claude_verify_events \
      --events ../cpb_gap_audit/week_sprites/events.csv \
      --backend api --model claude-haiku-4-5 --limit 40
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import re
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

EVENT_FIELDS = [
    "frame", "t", "event", "subtype", "team", "track_id",
    "x_ft", "y_ft", "x_start_ft", "y_start_ft", "x_end_ft", "y_end_ft", "meta",
]

SYSTEM_PROMPT = """You are an expert NHL video-analytics reviewer verifying output from an
automated computer-vision event detector. The detector labels on-ice events
from player/puck tracking data in centered NHL rink feet:
- x ranges from -100 to +100 (goal lines at x=-89 and x=+89; net mouth |y|<=4.3)
- blue lines at x=-25 and x=+25 (neutral zone is |x|<=25)
- faceoff dots at x=±69, y=±22; boards at y=-42.5 to +42.5
Events can be wrong: mislabeled types, wrong outcomes, duplicated or physically
implausible calls.

For each event you receive its fields plus the neighboring events in the
same play sequence. Judge whether the label is consistent with the geometry
and sequence. Respond ONLY with a JSON array, one object per input event,
in the same order:

[{"i": <event index>, "verdict": "keep|reclassify|drop",
  "event": "<corrected event type or same>", "subtype": "<corrected or same>",
  "confidence": <0.0-1.0>, "note": "<short reason>"}]

Rules:
- "keep" when the label is plausible; you may still lower confidence.
- "reclassify" only when evidence clearly supports a different existing type
  (e.g. SHOT_ATTEMPT that is really a pass, PASS_COMPLETE that is a turnover).
- "drop" only for physically impossible or duplicate events.
- SHOT_ATTEMPT outcomes in meta (SOG/SAVE/MISS/BLOCK/GF) should agree with
  position/velocity; flag contradictions as reclassify with corrected subtype.
- Do not invent new event types; use the detector's vocabulary.
- Be conservative: when unsure, keep with lower confidence rather than reclassify.
"""


def load_events(path: Path) -> list[dict]:
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def sequence_key(row: dict) -> tuple:
    return (row.get("game_id", ""), row.get("event_id", ""))


def build_batches(rows: list[dict], batch_size: int) -> list[list[dict]]:
    """Group by game, keep play order, chunk into batches."""
    by_game: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        by_game[r.get("game_id", "")].append(r)
    for g in by_game.values():
        g.sort(key=lambda r: (float(r.get("frame", 0) or 0), float(r.get("t", 0) or 0)))
    flat = [r for g in by_game.values() for r in g]
    return [flat[i : i + batch_size] for i in range(0, len(flat), batch_size)]


def event_line(idx: int, r: dict) -> str:
    meta = (r.get("meta") or "").replace("\n", " ")
    return (
        f'[{idx}] {r.get("event")}/{r.get("subtype") or "-"} team={r.get("team")} '
        f't={r.get("t")}s xy=({r.get("x_ft")},{r.get("y_ft")}) '
        f'seg=({r.get("x_start_ft")},{r.get("y_start_ft")})->({r.get("x_end_ft")},{r.get("y_end_ft")}) '
        f'{meta}'
    )


def context_for(rows: list[dict], positions: dict[int, int]) -> str:
    """Render batch lines in chronological order (neighbors appear inline)."""
    return "\n".join(event_line(i, r) for i, r in enumerate(rows))


def call_api(prompt: str, model: str, max_tokens: int = 8192,
             system: str | None = None) -> str:
    import anthropic

    client = anthropic.Anthropic()
    msg = client.messages.create(
        model=model,
        max_tokens=max_tokens,
        system=SYSTEM_PROMPT if system is None else system,
        messages=[{"role": "user", "content": prompt}],
    )
    return "".join(b.text for b in msg.content if b.type == "text")


def call_ollama(prompt: str, model: str, system: str = "") -> str:
    import urllib.request

    full_prompt = f"{system}\n\n{prompt}" if system else prompt
    # 56 event verdicts measured ~3200 tokens. A 2048 cap truncates the JSON
    # array, and the parser then reports that the response had no array.
    body = json.dumps(
        {
            "model": model,
            "prompt": full_prompt,
            "stream": False,
            "think": False,
            "keep_alive": "30m",
            "options": {"temperature": 0, "num_ctx": 16384, "num_predict": 8192},
        }
    ).encode()
    req = urllib.request.Request(
        "http://localhost:11434/api/generate", data=body,
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=900) as resp:
        payload = json.loads(resp.read())
    text = payload.get("response") or ""
    if payload.get("done_reason") == "length":
        raise RuntimeError(
            f"ollama output truncated after {len(text)} chars (done_reason=length)"
        )
    return text


# OpenAI-compatible chat-completions providers. Each entry:
#   url, token env var, default model.
OPENAI_COMPAT_PROVIDERS = {
    "github": (
        "https://models.github.ai/inference/chat/completions",
        ("GITHUB_TOKEN", "GH_TOKEN"),
        "openai/gpt-4o-mini",
    ),
    "gemini": (
        "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions",
        ("GEMINI_API_KEY", "GOOGLE_API_KEY"),
        "gemini-2.5-flash",
    ),
    "openrouter": (
        "https://openrouter.ai/api/v1/chat/completions",
        ("OPENROUTER_API_KEY",),
        "meta-llama/llama-3.3-70b-instruct:free",
    ),
}


def _chat_completions(url: str, token: str, model: str, messages: list[dict],
                      max_tokens: int = 8192, temperature: float = 0) -> str:
    """POST an OpenAI-style chat request; returns assistant text. Retries 429/5xx."""
    import time
    import urllib.error
    import urllib.request

    body = json.dumps({
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }).encode()
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {token}",
        "Accept": "application/json",
    }
    if "github" in url:
        headers["X-GitHub-Api-Version"] = "2022-11-28"
        headers["Accept"] = "application/vnd.github+json"
    req = urllib.request.Request(url, data=body, headers=headers)
    last_err: Exception | None = None
    for attempt in range(4):
        try:
            with urllib.request.urlopen(req, timeout=120) as resp:
                raw = resp.read()
            data = json.loads(raw)
            return data["choices"][0]["message"]["content"]
        except urllib.error.HTTPError as e:
            last_err = e
            if e.code in (429, 500, 502, 503) and attempt < 3:
                time.sleep(20 * (attempt + 1))
                continue
            raise RuntimeError(f"chat API HTTP {e.code}: {e.read()[:200]!r}") from e
        except (json.JSONDecodeError, KeyError, IndexError) as e:
            raise RuntimeError(f"chat API bad response: {raw[:200]!r}") from e
    raise RuntimeError(f"chat API failed: {last_err}")


def call_openai_compatible(prompt: str, backend: str, model: str,
                           system: str = "", max_tokens: int = 8192) -> str:
    url, envs, _default = OPENAI_COMPAT_PROVIDERS[backend]
    token = ""
    for env in envs:
        token = os.environ.get(env) or ""
        if token:
            break
    if not token:
        raise RuntimeError(f"{backend} backend needs one of: {', '.join(envs)}")
    messages = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": prompt})
    return _chat_completions(url, token, model, messages, max_tokens=max_tokens)


def call_github(prompt: str, model: str, max_tokens: int = 8192,
                system: str | None = None) -> str:
    """GitHub Models chat-completions endpoint (OpenAI-compatible, free tier)."""
    return call_openai_compatible(
        prompt, "github", model,
        system=SYSTEM_PROMPT if system is None else system,
        max_tokens=max_tokens,
    )


def call_cli(prompt: str, system: str | None = None) -> str:
    sys_prompt = SYSTEM_PROMPT if system is None else system
    full_prompt = f"{sys_prompt}\n\n{prompt}" if sys_prompt else prompt
    proc = subprocess.run(
        ["claude", "-p", full_prompt],
        input="",
        capture_output=True,
        text=True,
        timeout=600,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"claude -p failed: {proc.stderr.strip()[:300]}")
    return proc.stdout


def extract_json_array(text: str) -> list[dict]:
    text = re.sub(r"<think>.*?</think>", "", text or "", flags=re.S)
    dec = json.JSONDecoder()
    pos = 0
    while True:
        idx = text.find("[", pos)
        if idx < 0:
            break
        try:
            obj, _ = dec.raw_decode(text, idx)
            if isinstance(obj, list):
                return obj
        except json.JSONDecodeError:
            pass
        pos = idx + 1
    snippet = (text or "").replace("\n", " ")[:180]
    raise ValueError(f"no JSON array in response ({len(text or '')} chars): {snippet}")


def call_backend(prompt: str, backend: str, model: str, system: str | None = None) -> str:
    """system=None uses the verifier SYSTEM_PROMPT; pass a custom system prompt
    (or "" for none) when calling from other layers like game_intel."""
    sys_prompt = SYSTEM_PROMPT if system is None else system
    if backend == "api":
        return call_api(prompt, model, system=sys_prompt)
    if backend == "ollama":
        return call_ollama(prompt, model, system=sys_prompt)
    if backend == "cli":
        return call_cli(prompt, system=sys_prompt)
    if backend in OPENAI_COMPAT_PROVIDERS:
        return call_openai_compatible(prompt, backend, model, system=sys_prompt)
    return call_cli(prompt, system=sys_prompt)


def verify_batch(rows: list[dict], backend: str, model: str) -> list[dict]:
    prompt = (
        "Verify these detected NHL events. Event list:\n\n"
        + context_for(rows, {})
        + "\n\nReturn the JSON array of verdicts only."
    )
    try:
        text = call_backend(prompt, backend, model)
        verdicts = extract_json_array(text)
    except (ValueError, json.JSONDecodeError, RuntimeError):
        # one retry asking for pure JSON
        retry = prompt + "\n\nIMPORTANT: output ONLY the raw JSON array, no prose."
        try:
            text = call_backend(retry, backend, model)
            verdicts = extract_json_array(text)
        except (ValueError, json.JSONDecodeError, RuntimeError):
            if len(rows) <= 1:
                raise
            mid = max(1, len(rows) // 2)
            return verify_batch(rows[:mid], backend, model) + verify_batch(rows[mid:], backend, model)
    by_i = {v.get("i"): v for v in verdicts if isinstance(v, dict)}
    out = []
    for i, r in enumerate(rows):
        v = by_i.get(i, {})
        out.append(
            {
                **{k: r.get(k, "") for k in EVENT_FIELDS},
                "verifier_verdict": v.get("verdict", "error"),
                "verifier_event": v.get("event", r.get("event", "")),
                "verifier_subtype": v.get("subtype", r.get("subtype", "")),
                "verifier_confidence": v.get("confidence", ""),
                "verifier_note": (v.get("note") or "").replace("\n", " ")[:200],
            }
        )
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--events", required=True, type=Path)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--backend", choices=["api", "cli", "ollama", "github", "gemini", "openrouter"], default="api")
    ap.add_argument("--model", default=None,
                    help="claude model name for api/cli; ollama tag for ollama backend")
    ap.add_argument("--batch-size", type=int, default=20)
    ap.add_argument("--limit", type=int, default=0, help="max events (0=all)")
    ap.add_argument("--game-id", default="", help="only this game_id")
    args = ap.parse_args()

    rows = load_events(args.events)
    if args.game_id:
        rows = [r for r in rows if r.get("game_id") == args.game_id]
    if args.limit:
        rows = rows[: args.limit]

    model = args.model or (
        "qwen3:1.7b" if args.backend == "ollama"
        else OPENAI_COMPAT_PROVIDERS[args.backend][2] if args.backend in OPENAI_COMPAT_PROVIDERS
        else "claude-haiku-4-5"
    )

    batches = build_batches(rows, args.batch_size)
    print(f"{len(rows)} events in {len(batches)} batches (backend={args.backend}, model={model})")

    verified: list[dict] = []
    for bi, batch in enumerate(batches):
        try:
            verified.extend(verify_batch(batch, args.backend, model))
        except Exception as e:  # keep original rows, mark error
            print(f"batch {bi} failed: {e}", file=sys.stderr)
            for r in batch:
                verified.append(
                    {
                        **{k: r.get(k, "") for k in EVENT_FIELDS},
                        "verifier_verdict": "error",
                        "verifier_event": "", "verifier_subtype": "",
                        "verifier_confidence": "", "verifier_note": str(e)[:200],
                    }
                )
        if (bi + 1) % 10 == 0:
            print(f"  {bi + 1}/{len(batches)} batches done")

    out = args.out or args.events.with_name(args.events.stem + "_verified.csv")
    fieldnames = EVENT_FIELDS + [
        "verifier_verdict", "verifier_event", "verifier_subtype",
        "verifier_confidence", "verifier_note",
    ]
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(verified)

    from collections import Counter

    stats = Counter(r["verifier_verdict"] for r in verified)
    report = {
        "events": len(verified),
        "verdicts": dict(stats),
        "output": str(out),
        "model": model,
        "backend": args.backend,
    }
    report_path = out.with_suffix(".report.json")
    report_path.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    if stats.get("error"):
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
