"""Run final evaluation, generalization, and plotting for trained checkpoints."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.evaluation import run_final_evaluation, run_full_generalization
from src.io_utils import save_all_results
from src.paths import CONFIG_DIR, OUTPUT_DIR, ensure_project_dirs
from src.plotting import (
    plot_dense_training_curves,
    plot_final_metric_bars,
    plot_generalization_grid,
    plot_learning_curves,
)


def load_config(path: Path) -> dict:
    with open(path, "r") as f:
        return json.load(f)


def model_configs_from_matrix(model_matrix: list[dict]) -> dict:
    return {
        entry["model_name"]: {
            "model_path": str(OUTPUT_DIR / f"{entry['model_name']}.zip"),
            "use_safety_reward": entry["use_safety_reward"],
        }
        for entry in model_matrix
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate all trained highway-driving agents.")
    parser.add_argument("--config", type=Path, default=CONFIG_DIR / "default_config.json")
    parser.add_argument("--skip-plots", action="store_true")
    args = parser.parse_args()

    ensure_project_dirs()
    cfg = load_config(args.config)
    model_matrix = cfg["models"]
    training_cfg = cfg["training"]
    model_configs = model_configs_from_matrix(model_matrix)

    missing = [name for name, c in model_configs.items() if not Path(c["model_path"]).exists()]
    if missing:
        raise RuntimeError(f"Missing checkpoints: {missing}. Run scripts/train_all.py first.")

    final_summary, final_details = run_final_evaluation(
        model_configs=model_configs,
        n_eval_episodes=training_cfg["final_eval_episodes"],
    )
    print("\nFinal summary table:")
    print(pd.DataFrame(final_summary).T.to_string())

    final_gen_results, final_gen_df = run_full_generalization(
        model_configs=model_configs,
        traffic_densities=tuple(training_cfg["traffic_densities"]),
        n_eval_episodes=training_cfg["final_eval_episodes"],
    )

    if not args.skip_plots:
        final_csv_files = {
            entry["model_name"]: str(OUTPUT_DIR / f"{entry['model_name']}.csv")
            for entry in model_matrix
        }
        plot_learning_curves(final_csv_files, save_name="final_learning_curves.png")
        plot_final_metric_bars(final_summary, save_prefix="final")
        plot_generalization_grid(final_gen_df, save_name="final_generalization.png")
        plot_dense_training_curves(
            model_names=[entry["model_name"] for entry in model_matrix],
            save_name="final_dense_training_curves.png",
            smoothing_window=100,
        )

    save_all_results(final_summary, final_details, final_gen_results, final_gen_df, prefix="final")


if __name__ == "__main__":
    main()
