#!/usr/bin/env python3
"""GitHub Actions entry: 3-clip play-log QC on free CPU runners."""
from __future__ import annotations
import os, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parent
os.environ.setdefault("HOCKEY_ROOT", str(ROOT))
os.environ.setdefault("HOCKEY_WEIGHTS_DIR", str(ROOT))
os.environ.setdefault("HOCKEY_QC_DIR", str(ROOT / "nhl_10k_qc"))
os.environ.setdefault("QC_N_CLIPS", "3")
os.environ.setdefault("MAX_CLIP_SEC", "12")
os.environ.setdefault("QC_OUT_WIDTH", "960")  # smaller for CPU
os.environ.setdefault("QC_SKIP_RENDER", "1")  # events/playlog only on CPU runners
os.environ.setdefault("CLIP_TIMEOUT_SEC", "1500")
os.environ.setdefault("PYTHONUNBUFFERED", "1")
sys.path.insert(0, str(ROOT / "hockey_research"))
import runpy
runpy.run_path(str(ROOT / "hockey_research" / "qc_few_clips.py"), run_name="__main__")
