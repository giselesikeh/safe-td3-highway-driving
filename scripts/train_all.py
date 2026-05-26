"""Train all four models in the experiment matrix."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.paths import CONFIG_DIR, OUTPUT_DIR, ensure_project_dirs
from src.training import run_full_training_matrix


def load_config(path: Path) -> dict:
    with open(path, "r") as f:
        return json.load(f)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train TD3/FastTD3-style highway-driving agents.")
    parser.add_argument("--config", type=Path, default=CONFIG_DIR / "default_config.json")
    parser.add_argument("--timesteps", type=int, default=None, help="Override timesteps per model.")
    parser.add_argument("--eval-freq", type=int, default=None, help="Override evaluation frequency.")
    args = parser.parse_args()

    ensure_project_dirs()
    cfg = load_config(args.config)
    training_cfg = cfg["training"]
    total_timesteps = args.timesteps or training_cfg["total_timesteps_per_model"]
    eval_freq = args.eval_freq or training_cfg["eval_frequency"]
    n_eval_episodes = training_cfg["training_eval_episodes"]
    model_matrix = cfg["models"]

    print("Starting full training matrix")
    print(f"Outputs will be saved to: {OUTPUT_DIR}")
    print(f"Timesteps per model: {total_timesteps:,}")

    run_full_training_matrix(
        model_matrix=model_matrix,
        total_timesteps=total_timesteps,
        eval_freq=eval_freq,
        n_eval_episodes=n_eval_episodes,
    )


if __name__ == "__main__":
    main()
