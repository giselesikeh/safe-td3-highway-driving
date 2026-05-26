"""Centralized project paths."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = PROJECT_ROOT / "outputs"
CURVES_DIR = PROJECT_ROOT / "curves"
VIDEOS_DIR = PROJECT_ROOT / "videos"
CONFIG_DIR = PROJECT_ROOT / "configs"


def ensure_project_dirs() -> None:
    """Create local output directories used by training and evaluation."""
    for directory in (OUTPUT_DIR, CURVES_DIR, VIDEOS_DIR):
        directory.mkdir(parents=True, exist_ok=True)
