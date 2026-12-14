# NHL 10K QC via GitHub Actions (free, no card)

Runs **3 highlight clips** with play-log overlays on **GitHub-hosted CPU runners**.

Public repo → unlimited Actions minutes. No Colab/Kaggle/Paperspace.

## Trigger
Actions → **NHL 3-clip play-log QC** → Run workflow

Required secrets:
- `KAGGLE_TOKEN` (KGAT_…) **or** `KAGGLE_USERNAME` + `KAGGLE_KEY`
- dataset: `emily99102/nhl-10k-runtime`

## Outputs
Artifact `nhl-10k-qc`: `qc_report.json`, `playlog.json`, `overlay.mp4`, stills.
