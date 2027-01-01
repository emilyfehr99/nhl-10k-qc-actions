# NHL 10K QC via GitHub Actions (free, no card)

Broadcast hockey video is scored against what the play and the rink actually show. Detections, tracking, and events are produced from the video. NHL play-by-play and the scorebug are grading inputs only. They are never passed into the detector.

Public repo. GitHub-hosted CPU runners. Weights come from GitHub Release `weights-v2`.

## Workflows

| Workflow | What it does |
|---|---|
| **NHL 3-clip play-log QC** | Three highlight clips with play-log overlays. Artifact `nhl-10k-qc`. |
| **NHL goal overlays** | One overlay per goal highlight for a game id. Artifact `goal-overlay-<clip id>`. |
| **NHL game videos** | Full games from a listing page, rendered in segments and concatenated. |
| **Full game (condensed, sharded)** | Condensed game split across runners, then scored against NHL play-by-play. The scorebug is the answer key for goal times and visible shots. |
| **QC replay segments** | Replay-segment QC. |
| **QC period matrix** | Period chunks from a GitHub Release, then an aggregate report. |
| **Grayscale detector ablation** | Detector ablation on grayscale frames. |
| **CVFH self-train** | Rink segmentation fine-tune, published only if the gate passes. |
| **NHL intel backlog** | Intelligence reports from verified event artifacts. |

CPU is slower than a T4. The 3-clip job timeout is 350 minutes.

## Local checks

```bash
python3 -m pytest -q tests --noconftest
```

```bash
python3 hockey_research/evaluate.py \
  --events /path/to/events.csv \
  --game-id 2025020011 \
  --scorebug-rows /path/to/scorebug_rows.json \
  --event-id 258 \
  --period 3 \
  --meta /path/to/meta.json \
  --pucks /path/to/pucks.csv \
  --players /path/to/players_tracked.csv \
  --out /tmp/scoreboard.json
```

Scorebug rows are a JSON list of clock reads. Pass `--video-goal-t` and `--alignment-verified` only after the sprite clock has been checked against the video. Without that check, foot error is withheld.

Board-visibility proxies on a real cache:

```bash
python3 hockey_research/bench_board_visibility.py /path/to/cache --out /tmp/board_bench.json
```

That script does not treat synthetic tracks as accuracy. Visibility-class accuracy needs human labels.

## Measurement rules

- Ground truth grades the output. It does not feed detection.
- An event is scored only when its period and scorebug clock are visible in the video.
- Matching is one-to-one, same type, same team, within ±3 seconds.
- A prediction outside the readable clock window is reported separately. It is not a false positive.
- Scorebug-synthesized goals (`synth=scorebug`) are excluded from the detector score.
- Passes and zone entries have no NHL truth. Label them in `qc_runs/label_passes_zone_entries.csv`. Do not auto-label.

Details: [docs/SCOREBOARD.md](docs/SCOREBOARD.md), [docs/BOARD_VISIBILITY.md](docs/BOARD_VISIBILITY.md).

## Phase 1 score

One goal clip was scored. This is not the 10-clip baseline.

Clip: OTT at TBL, game `2025020011`, NHL event `258`, period 3. Detector commit `133f904`. Settings: stride 2, fast mode, puck image size 960. Report: `qc_runs/phase1_scoreboard.json`.

The scorebug clock was readable from 0.0 s to 33.53 s. Four play-by-play events mapped into that window. 202 others stayed unmapped: 155 from another period, 47 because the clock was not visible.

| Type | TP | FP | FN | Precision | Recall |
|---|---:|---:|---:|---:|---:|
| Goal | 0 | 0 | 1 | — | 0.00 |
| Shot on goal | 0 | 0 | 1 | — | 0.00 |
| Missed shot | 0 | 1 | 0 | 0.00 | — |
| Blocked shot | 0 | 0 | 0 | — | — |
| Faceoff | 0 | 0 | 1 | — | 0.00 |
| Giveaway | 0 | 0 | 1 | — | 0.00 |
| Takeaway | 0 | 0 | 0 | — | — |

Calibrated frames: 1324/2115 = 62.6%. Frames with an observed puck: 271/2115 = 12.81%.

The faceoff false negative is not a verified miss. NHL stamped that faceoff at 18:13, the same stopped clock as the goal, so the clock map placed it at 18.52 s. The video at that time is still the goal scramble.

Sprite foot error was withheld. Period-3 orientation agrees: play-by-play x = -80, sprite puck x = -88.91. The puck crossing was not observed, so sprite time alignment is unverified.

On this game, `details.eventOwnerTeamId` is the shooter on blocked shots (32/32), the faceoff winner (55/55), and the listed player's team on giveaways (29/29) and takeaways (6/6).

## Cache outputs

A render cache can contain `events.csv`, `pucks.csv`, `players.csv`, `players_tracked.csv`, `homographies.npz`, and `meta.json`.

`meta.json` records `h_method` and `calib_frames`. Each calibration record keeps the method, residual, confidence, camera pose source, camera motion, and whether the frame starts a new shot.

Puck rows keep `observed` separate from later inference. `vis_state` records whether the puck was seen, partly hidden, behind a board, or temporarily unlocalizable. Completed events record `puck_provenance`, `puck_vis`, and `puck_uncertainty`.
