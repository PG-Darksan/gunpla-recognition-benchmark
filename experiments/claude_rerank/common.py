"""Shared paths for the claude_rerank experiment.

  GUNPLA_ROOT  repository root (default: two levels above this file)
  GUNPLA_DATA  rebuilt image data (default: <root>/data, git-ignored)
  RERANK_WORK  where contact sheets / answer key are written (default: <data>/claude_rerank)
"""
import json
import os
import sys
from pathlib import Path

ROOT = Path(os.environ.get("GUNPLA_ROOT", Path(__file__).resolve().parents[2]))
DATA = Path(os.environ.get("GUNPLA_DATA", ROOT / "data"))
WORK = Path(os.environ.get("RERANK_WORK", DATA / "claude_rerank"))
EXP_DIR = Path(__file__).resolve().parent
RESULTS = EXP_DIR / "results"
SCRIPTS = ROOT / "scripts"
ASSETS = ROOT / "docs" / "assets"
PUBLISHED = ROOT / "docs" / "data" / "benchmark_data.json"

sys.path.insert(0, str(SCRIPTS))

TIERS = ["T1_pose", "T2_closeup", "T3_wild_bg", "T4_hard_deg"]


def load_published():
    return json.loads(PUBLISHED.read_text())
