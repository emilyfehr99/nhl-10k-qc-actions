# NHL 10K QC via GitHub Actions (free, no card)

Runs **3 highlight clips** with play-log overlays on **GitHub-hosted CPU runners**.

Public repo → unlimited Actions minutes. Not Colab / Kaggle / Paperspace.

Weights come from GitHub Release `weights-v2` (no Kaggle secret needed).

## Trigger
Actions → **NHL 3-clip play-log QC** → Run workflow

Actions → **NHL goal overlays** → Run workflow. Input is the NHL game id (default `2026020540`, TBL at PIT). One job per goal highlight. Artifact `goal-overlay-<clip id>` is the burned MP4.

Actions → **NHL game videos** → Run workflow. The job starts `video_pull` (the `/download` API) and runs the model on every full-game replay on that listing page. Default is the share link, page 1, 480p, seconds 300–360 (no full-game download). Set `full_game` to pull the whole file. One job per video. Artifact `game-model-p<page>i<index>` is the burned MP4.

## Outputs
Artifact `nhl-10k-qc`: `qc_report.json`, `playlog.json`, `overlay.mp4`, stills.

CPU is slower than a T4 (~tens of minutes per clip). Job timeout is 350 minutes.
