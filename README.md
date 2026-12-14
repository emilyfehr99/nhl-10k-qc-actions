# NHL 10K QC via GitHub Actions (free, no card)

Runs **3 highlight clips** with play-log overlays on **GitHub-hosted CPU runners**.

Public repo → unlimited Actions minutes. Not Colab / Kaggle / Paperspace.

Weights come from GitHub Release `weights-v1` (no Kaggle secret needed).

## Trigger
Actions → **NHL 3-clip play-log QC** → Run workflow

## Outputs
Artifact `nhl-10k-qc`: `qc_report.json`, `playlog.json`, `overlay.mp4`, stills.

CPU is slower than a T4 (~tens of minutes per clip). Job timeout is 350 minutes.
