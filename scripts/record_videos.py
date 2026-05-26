"""Record final multi-episode rollout videos for trained checkpoints."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.paths import CONFIG_DIR, OUTPUT_DIR, ensure_project_dirs
from src.video import load_models_for_video, record_all_final_videos


def load_config(path: Path) -> dict:
    with open(path, "r") as f:
        return json.load(f)


def main() -> None:
    parser = argparse.ArgumentParser(description="Record rollout videos for trained models.")
    parser.add_argument("--config", type=Path, default=CONFIG_DIR / "default_config.json")
    parser.add_argument("--episodes", type=int, default=5)
    args = parser.parse_args()

    ensure_project_dirs()
    cfg = load_config(args.config)
    model_configs = {
        entry["model_name"]: {
            "model_path": str(OUTPUT_DIR / f"{entry['model_name']}.zip"),
            "use_safety_reward": entry["use_safety_reward"],
        }
        for entry in cfg["models"]
    }

    missing = [name for name, c in model_configs.items() if not Path(c["model_path"]).exists()]
    if missing:
        raise RuntimeError(f"Missing checkpoints: {missing}. Run scripts/train_all.py first.")

    loaded = load_models_for_video(model_configs)
    record_all_final_videos(loaded, n_episodes=args.episodes)


if __name__ == "__main__":
    main()
