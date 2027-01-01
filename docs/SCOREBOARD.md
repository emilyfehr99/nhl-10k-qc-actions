# Play-by-play scoreboard

`hockey_research/evaluate.py` grades `events.csv` against NHL play-by-play. The detector never reads this score.

## What is graded

Goals, shots on goal, missed shots, blocked shots, faceoffs, giveaways, and takeaways.

Video time is not game time. A play-by-play event is visible only when a scorebug read in the same period has a remaining clock within 1.0 second of that event. Regulation remaining clock is `1200 - elapsed`. Overtime is left unmapped unless a later scorer supplies the overtime length.

For a single-goal clip, pass the NHL `eventId`. That names the clip goal. Other events in the clip are still mapped by clock.

`full_game.nhl_shots_in_video` is reused as a shot cross-check. It infers period from clock resets and starts at period 1. A highlight that starts in period 2 or 3 needs `--period`. On the Phase 1 clip, that helper returned no shots for this reason. Clip scoring used `--period 3`.

## Team ownership

Checked on game `2025020011` before scoring:

- Blocked shot owner is the shooting team, 32/32. The detector's `BLOCKED_SHOT.team` is the blocking team, so the scorer compares the other team.
- Faceoff owner is the winning team, 55/55.
- Giveaway owner is the team that lost the puck. The detector's turnover team is the team that gained the puck, so a `GIVEAWAY` prediction is flipped before the match.
- Takeaway owner is the team that gained the puck. `TAKEAWAY` and `PASS_INTERCEPT` keep the detector team.

A prediction with no team cannot match. It counts as a false positive.

`SHOT_ATTEMPT` becomes a shot on goal when the subtype or meta contains `SOG`, and a missed shot when it contains `WIDE` or `MISS`. An unknown shot outcome is excluded and listed. A turnover with no takeaway, intercept, or giveaway subtype is also excluded.

Rows with `synth=scorebug` are excluded. Those goals came from the scoreboard, not from the video detector.

## Matching

One-to-one, same mapped type, same team, within ±3 seconds. Closest time wins. One prediction cannot claim two truth events.

Only truth events with a visible clock are scored. Unmapped events are counted by reason: `other_period`, `clock_not_visible`, `no_regulation_clock`, or `clip_event_clock_not_read`.

Predictions before the first clock read or after the last clock read are listed as `outside_clock_window`. They are not false positives, because the play-by-play time cannot be placed on the video.

A faceoff stamped with the same stopped clock as a goal can map to the goal time. Check the frame before treating that faceoff as a miss.

## Coverage

- Calibrated percent: frames in `meta.json` `h_method` whose method is not `none`.
- Observed-puck percent: frames whose puck row has `observed` true, divided by the processed frame count.

Predicted puck positions do not count as observed.

## Goal sprites

Sprite JSON is fetched with a `https://www.nhl.com/` Referer and Origin. Feet are `x/12 - 100` and `y/12 - 42.5`.

Before any foot error:

1. Check period and `homeTeamDefendingSide`. The sign of the play-by-play goal x must agree with the sprite puck nearest the net.
2. Check that the sprite goal frame lines up with the video time of the puck crossing.

If either check fails, the report says why and omits the error. Player error, when reported, is nearest-foot distance. It is not identity-matched.

## Passes and zone entries

NHL play-by-play does not provide pass or zone-entry truth for this scorer. Use `qc_runs/label_passes_zone_entries.csv`:

`clip_id, game_id, video_id, frame, t_video, event_type, team, player_id, x_start_ft, y_start_ft, x_end_ft, y_end_ft, directly_observed, confidence, notes`

Leave a row blank rather than guessing.

## Phase 1 result

See `qc_runs/phase1_scoreboard.json` and the README table. That run is one clip. It is not the held-out baseline.
